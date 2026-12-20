#!/usr/bin/env python3
"""Uptake metrics for Stage II: how often the composer's executed plan differs from the counterfactual plan it produces for
the same task with an idle serving-state table (decision sensitivity), net of the repeat-call noise floor, and related
per-step counts."""
import json, os, sys
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)
sys.path.insert(0, os.path.join(ROOT, "symbiosys/stage1"))
try:
    import menu as M
except Exception:
    M = None
BENCHES = ("bcp", "tp", "bcb", "foqa", "hotpotqa", "humaneval_pro")
SLOWED = ("consider offloading", "offload more")
SKIP_KEYS = ("reason", "matched_rules", "parsed", "load_band_used")


def active_steps(bench, plan):
    """steps whose LLM call(s) run under this plan: 'always' steps; param truthy (bool True / int > 0); ensemble only with n_samples > 1;
    tied steps (query_fanout) follow their parent; unknown bench -> every step in the plan's tiers"""
    if M is None or not plan:
        return None
    act = set()
    for s in M.steps(bench):
        p = s.get("param")
        if s.get("tied_to"):
            continue
        if s.get("always"):
            act.add(s["name"]); continue
        if s["name"] == "ensemble":
            if (plan.get("n_samples") or 1) > 1 or plan.get("recall"): act.add("ensemble")
            continue
        if p is None:
            act.add(s["name"]); continue
        v = plan.get(p)
        if (isinstance(v, bool) and v) or (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            act.add(s["name"])
    return act


def exec_sig(bench, plan, tiers, caps=None, variants=None):
    """signature of what EXECUTES: tiers of active steps + params + caps of active steps (clamped to the executor's [256, 32768] so a plan's raw
    cap and the executed clamped cap compare equal). Variants are NOT part of the signature: they are a deterministic function
    of the tier (auto-applied on S/M when a variant exists) and the executed/plan representations differ (plan lists requested steps, the executor
    records applied ones), which produced a false 'noise' signal on hotpotqa/humaneval_pro."""
    plan = plan or {}; tiers = tiers or {}; act = active_steps(bench, plan)
    keys = sorted(k for k in plan if k not in SKIP_KEYS and not k.endswith("_tier"))
    t = {s: tiers.get(s) for s in sorted(tiers) if act is None or s in act}
    cl = lambda v: int(max(256, min(32768, int(v)))) if isinstance(v, (int, float)) and v else None
    return json.dumps({"tiers": t, "params": {k: plan.get(k) for k in keys}, "caps": {s: cl(v) for s, v in sorted((caps or {}).items()) if (act is None or s in act) and cl(v)}}, sort_keys=True)


def moves(bench, plan_a, tiers_a, plan_b, tiers_b):
    """a (executed) vs b (counterfactual): list of 'step:tb->ta' for active steps + param changes"""
    act = active_steps(bench, plan_a) or set(tiers_a or {})
    out = []
    for s in sorted(set(tiers_a or {}) | set(tiers_b or {})):
        if s in act and (tiers_a or {}).get(s) != (tiers_b or {}).get(s): out.append(f"{s}:{(tiers_b or {}).get(s)}->{(tiers_a or {}).get(s)}")
    for k in sorted(set(plan_a or {}) | set(plan_b or {})):
        if k in SKIP_KEYS or k.endswith("_tier"): continue
        if (plan_a or {}).get(k) != (plan_b or {}).get(k): out.append(f"{k}:{(plan_b or {}).get(k)}->{(plan_a or {}).get(k)}")
    return out


def defaults_sig(bench, template_tiers, defaults):
    return exec_sig(bench, defaults, {s: template_tiers.get(s, "L") for s in template_tiers}, {}, {})


def compliance(bench, rec, template_tiers):
    """-> dict(n_slowed, moved_to_normal, kept_with_reason, used_hot, blind) for one task"""
    bands = rec.get("band_at_start") or {}; slow = rec.get("slowdown_at_start") or {}; d = rec.get("decisions") or {}; tiers = d.get("tiers") or {}
    plan = rec.get("params") or {}; act = active_steps(bench, plan) or set(tiers)
    reason = str(d.get("reason_cv") or "")
    n = moved = kept = 0; hot = False
    for s, t in tiers.items():
        if s not in act: continue
        t0 = template_tiers.get(s, "L"); b0 = bands.get(t0, "unknown"); b1 = bands.get(t, "unknown")
        if b0 in SLOWED:
            n += 1
            if t != t0 and b1 == "normal": moved += 1
            elif t == t0 and len(reason) > 3: kept += 1
        if (slow.get(t) or 0) > 2.0: hot = True
    cf = d.get("cf_plan") or {}
    same_as_cf = bool(cf) and exec_sig(bench, plan, tiers, d.get("caps"), d.get("variants")) == exec_sig(bench, cf.get("params"), cf.get("tiers"), cf.get("caps"), cf.get("variants"))
    return {"n_slowed": n, "moved": moved, "kept": kept, "hot": hot, "blind": hot and same_as_cf}


def compute(policy_data, placebo_data, template_tiers_by_bench, defaults_by_bench=None, base_data=None):
    """policy_data / placebo_data: {bench: {"summary","records"}}; template_tiers_by_bench {bench: {step: tier}}; defaults_by_bench {bench: params};
    base_data = the condition's C1 baseline (Stage I policy off): U0 = counterfactual idle plan == the C1 record's OWN plan for the same item (the Stage I composer
    is parameter-adaptive); U0_defaults (vs template defaults) is reported beside for continuity"""
    out = {"per_bench": {}}
    T = {"n": 0, "cf": 0, "chg": 0, "rep": 0, "rep_chg": 0, "u0n": 0, "u0": 0, "u0d": 0, "slowed": 0, "moved": 0, "kept": 0, "hot": 0, "blind": 0, "paired": 0, "dj": [], "qb": 0, "qw": 0, "moves": {}}
    for b in BENCHES:
        P = policy_data.get(b)
        if not P: continue
        tt = template_tiers_by_bench.get(b) or {}; dflt = (defaults_by_bench or {}).get(b)
        C = (placebo_data or {}).get(b); cr = {r["item"]: r for r in (C or {}).get("records", [])}
        br = {r["item"]: r for r in ((base_data or {}).get(b) or {}).get("records", [])}
        B = {"n": 0, "cf": 0, "chg": 0, "rep": 0, "rep_chg": 0, "u0n": 0, "u0": 0, "u0d": 0, "slowed": 0, "moved": 0, "kept": 0, "hot": 0, "blind": 0, "paired": 0, "dj": [], "qb": 0, "qw": 0, "moves": {}}
        for r in P["records"]:
            B["n"] += 1; d = r.get("decisions") or {}; plan = r.get("params") or {}; tiers = d.get("tiers") or {}
            sig = exec_sig(b, plan, tiers, d.get("caps"), d.get("variants"))
            cf = d.get("cf_plan")
            if cf and cf.get("parsed", True):
                B["cf"] += 1; cs = exec_sig(b, cf.get("params"), cf.get("tiers"), cf.get("caps"), cf.get("variants"))
                if sig != cs:
                    B["chg"] += 1
                    for m in moves(b, plan, tiers, cf.get("params"), cf.get("tiers")): B["moves"][m] = B["moves"].get(m, 0) + 1
                bo = br.get(r["item"])
                if bo is not None:
                    B["u0n"] += 1; B["u0"] += int(cs == exec_sig(b, bo.get("params"), {s_: tt.get(s_, "L") for s_ in (cf.get("tiers") or {})}, {}, {}))
                    if dflt is not None: B["u0d"] += int(cs == defaults_sig(b, tt, dflt))
                elif dflt is not None:
                    B["u0n"] += 1; B["u0"] += int(cs == defaults_sig(b, tt, dflt)); B["u0d"] += int(cs == defaults_sig(b, tt, dflt))
            rp = d.get("repeat_plan")
            if rp and rp.get("parsed", True):
                B["rep"] += 1; B["rep_chg"] += int(sig != exec_sig(b, rp.get("params"), rp.get("tiers"), rp.get("caps"), rp.get("variants")))
            c = compliance(b, r, tt)
            B["slowed"] += c["n_slowed"]; B["moved"] += c["moved"]; B["kept"] += c["kept"]; B["hot"] += int(c["hot"]); B["blind"] += int(c["blind"])
            pc = cr.get(r["item"])
            if pc is not None:
                B["paired"] += 1
                if r.get("wall") is not None and pc.get("wall") is not None: B["dj"].append(r["wall"] - pc["wall"])
                B["qb"] += int(r["score"] > pc["score"]); B["qw"] += int(r["score"] < pc["score"])
        out["per_bench"][b] = summarise(B)
        for k in T:
            if k == "moves":
                for m, v in B["moves"].items(): T["moves"][m] = T["moves"].get(m, 0) + v
            elif k == "dj": T["dj"] += B["dj"]
            else: T[k] += B[k]
    out.update(summarise(T)); return out


def summarise(B):
    r = lambda a, b: round(a / b, 3) if b else None
    return {"n": B["n"], "U1": r(B["chg"], B["cf"]), "U1_n": B["cf"], "U1_noise": r(B["rep_chg"], B["rep"]), "U1_noise_n": B["rep"],
            "U1_excess": (round(B["chg"] / B["cf"] - B["rep_chg"] / B["rep"], 3) if (B["cf"] and B["rep"]) else None),
            "U0": r(B["u0"], B["u0n"]), "U0_n": B["u0n"], "U0_defaults": r(B["u0d"], B["u0n"]),
            "U2": {"paired": B["paired"], "mean_dJCT_s": round(sum(B["dj"]) / len(B["dj"]), 1) if B["dj"] else None, "quality_better": B["qb"], "quality_worse": B["qw"]},
            "U3": r(B["moved"], B["slowed"]), "U3_n_slowed_steps": B["slowed"], "U3_kept_with_reason": r(B["kept"], B["slowed"]),
            "U4": {"blind_tasks": B["blind"], "tasks_using_hot_pool": B["hot"], "of_tasks": B["n"]},
            "moves": dict(sorted(B["moves"].items(), key=lambda x: -x[1])[:10])}


def gates(u, g1=0.20, g0=0.80):
    """candidate gates: U1 - U1_noise >= .20 and U0 >= .80 (None when not measurable)"""
    if not u: return None
    ex = u.get("U1_excess"); u0 = u.get("U0")
    return {"U1_excess_ok": (ex is not None and ex >= g1), "U0_ok": (u0 is None or u0 >= g0), "U1_excess": ex, "U0": u0}


def render(u):
    if not u: return "(no uptake metrics)"
    L = [f"U1 decision sensitivity (executed plan != counterfactual idle-table plan, same task/guide, active steps): {u['U1']} of {u['U1_n']} tasks; "
         f"NOISE FLOOR (repeat call, same live table): {u['U1_noise']} of {u['U1_noise_n']}; excess U1 - noise = {u['U1_excess']} (gate >= .20)",
         f"U0 idle fidelity (idle-table plan == the baseline's OWN plan for the same task, C1 record): {u['U0']} of {u['U0_n']} (gate >= .80); vs template defaults only: {u.get('U0_defaults')} (the Stage I composer is parameter-adaptive, so defaults are NOT the reference)",
         f"U2 placebo (C3, idle table shown while loaded, executed) vs policy, same tasks: paired {u['U2']['paired']}, mean dJCT policy-placebo {u['U2']['mean_dJCT_s']} s, quality better {u['U2']['quality_better']} / worse {u['U2']['quality_worse']}",
         f"U3 band compliance = active steps on a slowed template pool that were MOVED to a normal pool: {u['U3']} of {u['U3_n_slowed_steps']} steps (kept with a stated reason: {u['U3_kept_with_reason']} — not compliance)",
         f"U4 load blindness = tasks using a > 2x pool with a plan identical to the idle-table plan: {u['U4']['blind_tasks']} of {u['U4']['tasks_using_hot_pool']} hot-pool tasks ({u['U4']['of_tasks']} tasks)",
         f"top moves (executed vs counterfactual): {json.dumps(u.get('moves'))}",
         "| bench | n | U1 | noise | excess | U0 | U2 dJCT s | q better/worse | U3 | kept w/ reason | U4 blind/hot |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b, v in u["per_bench"].items():
        L.append(f"| {b} | {v['n']} | {v['U1']} | {v['U1_noise']} | {v['U1_excess']} | {v['U0']} | {v['U2']['mean_dJCT_s']} | {v['U2']['quality_better']}/{v['U2']['quality_worse']} | {v['U3']} | {v['U3_kept_with_reason']} | {v['U4']['blind_tasks']}/{v['U4']['tasks_using_hot_pool']} |")
    return "\n".join(L)
