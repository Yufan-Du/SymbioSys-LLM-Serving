#!/usr/bin/env python3
"""Idle per-step tier A/B measurement of a frozen Stage I state (input to Stage II).

On the idle serving stack and the 20 offline items, with template defaults (no composer) and no scenario sentence:
  r0     the state as frozen, every step on L (the reference);
  cells  for every LLM step that runs under the template defaults, the same flow with only that step moved to S and to M
         (an S step gets an output cap = max(2 x the largest output of that step so far, 1024), >= 8192 for final-answer
         steps), plus the application's compensated-form cells (FORMS below; the digest prompts are human-written seeds).
Each cell records pass/score and their deltas against r0, the number of items whose pass flipped, the predicted online JCT
per item (jct_model.py, priced with the r0 runs of all applications measured so far, this application's flow replaced by
the cell), and the step's mean prompt/output tokens and finish=length count.
Writes $SYMBIOSYS_TIER_AB_DIR/<app>/{r0/, tier_ab/<cell>/, tier_ab.json, tier_ab.md}; tier_ab.md is the table the Stage II
examiner reads, tier_ab.json feeds stage2/build_capability_table.py.
usage: measure.py <app> r0|cells|all   (state: SYMBIOSYS_START_STATE, default experience/<app>/stage1.json)"""
import copy, glob, json, os, sys
APP = sys.argv[1]
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
AB_DIR = os.environ.get("SYMBIOSYS_TIER_AB_DIR", f"{WORK}/runs/stage1_tier_ab")
RUNS = f"{AB_DIR}/{APP}"
START = os.environ.get("SYMBIOSYS_START_STATE", f"{ROOT}/experience/{APP}/stage1.json")
os.environ["SYMBIOSYS_RUNS"] = RUNS                  # read by learn.py at import
os.environ["SYMBIOSYS_FORCE_DEFAULTS"] = "1"         # static variant: template defaults, no composer call
os.environ["SYMBIOSYS_NOSCEN"] = "1"                 # measured without the evaluation scenario sentence
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learn as L                                    # noqa: E402  (run_round, ITEMS, BINARY, log)
import jct_model as JM                               # noqa: E402
M = L.M
APPS = ("bcp", "tp", "bcb", "foqa", "hotpotqa", "humaneval_pro")

FLOOR_MIN, FLOOR_FINAL_MIN = 1024, 8192
FINAL_STEPS = {"code": ("generate", "review", "fail_resample", "test"), "tp": ("plan", "review"), "qa": ("answer", "review", "recall")}
DIGEST_SEED_PROMPT = ("Condense the gathered information below into the facts that bear on the question: every candidate answer with the evidence for and against it, "
                      "exact names, numbers, dates and quotes as they appear, and which source each comes from. Drop boilerplate and irrelevant passages. Keep it under 800 words. "
                      "Do not answer the question; produce the digest only.")
TP_DIGEST_SEED_PROMPT = ("Condense the reference information below into a compact table of the options relevant to this request: for each city/day the available flights or "
                         "self-driving/taxi legs with prices, the accommodations with price, rules and minimum nights, the restaurants with cuisine and cost, and the attractions. "
                         "Keep exact names and numbers as they appear; drop anything not needed for the plan. Do not write the plan; produce the digest only.")
FORMS = {
    "bcp": [("L_digest_once", {"digest": {"tier": "L", "default": True, "max_tokens": 4096, "prompt": DIGEST_SEED_PROMPT}})],
    "foqa": [("L_digest_once", {"digest": {"tier": "L", "default": True, "max_tokens": 4096, "prompt": DIGEST_SEED_PROMPT}})],
    "tp": [("L_digest_once_no_review", {"digest": {"tier": "L", "default": True, "max_tokens": 8192, "prompt": TP_DIGEST_SEED_PROMPT}, "review": {"default": False}}),
           ("L_digest_once", {"digest": {"tier": "L", "default": True, "max_tokens": 8192, "prompt": TP_DIGEST_SEED_PROMPT}})],
    "humaneval_pro": [("M_generate", {"generate": {"tier": "M"}}), ("S_generate", {"generate": {"tier": "S", "max_tokens": 8192}})],
}


def floors(steps):
    """S output caps: max(2 x the largest output of the step over the runs so far, 1024); final-answer steps >= 8192"""
    outs = {}
    for f in glob.glob(f"{RUNS}/r*/*.json") + glob.glob(f"{RUNS}/tier_ab/*/*.json"):
        if f.endswith(("round.json", "state.json")): continue
        try: d = json.load(open(f))
        except Exception: continue
        for c in d.get("calls") or []:
            if c.get("step"): outs.setdefault(c["step"], []).append(c.get("out") or 0)
    fl = {}
    for s in steps:
        xs = outs.get(s, []); fl[s] = int(max(2 * max(xs) if xs else 0, FLOOR_MIN))
        if s in FINAL_STEPS.get(M.family(APP), ()): fl[s] = max(fl[s], FLOOR_FINAL_MIN)
    return fl


def apply_floors(T):
    """raise caps below the floors; every S step carries a cap"""
    fl = floors([k for k, v in T.items() if isinstance(v, dict) and "tier" in v]); ch = {}
    for name, d in T.items():
        if not isinstance(d, dict) or "tier" not in d or name == "composer": continue
        cap = d.get("max_tokens")
        if cap is not None and cap < fl.get(name, FLOOR_MIN): ch[name] = (cap, fl[name]); d["max_tokens"] = fl[name]
        if d.get("tier") == "S" and cap is None: ch[name] = (None, fl[name]); d["max_tokens"] = fl[name]
    return T, ch


def active_steps(T):
    """LLM steps that run under the template defaults"""
    av = M.available(APP, T); dfl = M.defaults(APP, T); out = []
    for s in M.steps(APP):
        if s.get("tied_to") or s["name"] == "read_docs": continue          # read_docs = tool fetch, no LLM call
        name, par = s["name"], s["param"]; on = av.get(par or name, False)
        if par:
            v = dfl.get(par); on = on and (bool(v) if s["type"] == "bool" else int(v or 0) > 0)
        if name == "ensemble": on = on and int(dfl.get("n_samples", 1)) > 1
        if on: out.append(name)
    return out


def priced(d, recs):
    """predicted online JCT per item: the set = r0 of every measured application, this application's flow replaced by run d"""
    src = {b: f"{AB_DIR}/{b}/r0" for b in APPS if os.path.exists(f"{AB_DIR}/{b}/r0/round.json")}; src[APP] = d
    ld = JM.set_loads({b: r for b, r in ((b, JM.load_recs(p)) for b, p in src.items()) if r})
    for r in recs:
        cf = f"{d}/{r['item'].replace('/', '_')}.json"
        if os.path.exists(cf): r["pjct"] = round(JM.request_time(json.load(open(cf)).get("calls") or [], ld), 3)
    s = L.summ(recs); s["pjct_per_item"] = round(sum(r.get("pjct") or 0 for r in recs) / len(recs), 3)
    s["loads"] = {k: ld.get(k) for k in ("pf_k", "N_svc", "d_ms", "wait_factor")}; s["dir"] = d
    json.dump({"summary": s, "records": recs}, open(f"{d}/round.json", "w"), indent=1)
    return s, recs


def run(d, state):
    if os.path.exists(f"{d}/round.json"):
        j = json.load(open(f"{d}/round.json")); return j["summary"], j["records"]
    return L.run_round(d, state)


def base_state():
    st0 = json.load(open(START)); T0, e0 = M.validate_template(APP, st0["template"], force_tiered=True); assert not e0, e0
    T0, ch0 = apply_floors(T0)
    return {"template": T0, "floors_applied": ch0, "experience": st0.get("experience", ""), "experience_for_composer": st0.get("experience_for_composer", ""),
            "experience_tagged": st0.get("experience_tagged", ""), "parent": None, "tag": "r0", "start_state": os.path.relpath(START, ROOT)}


def r0():
    s, recs = run(f"{RUNS}/r0", base_state()); L.log("r0", APP, json.dumps({k: s.get(k) for k in ("pass", "score", "tier_calls", "mean_wall")}))


def cells():
    st = base_state(); T0 = st["template"]; d0 = f"{RUNS}/r0"
    bs, brecs = priced(d0, run(d0, st)[1]); bpass = {r["item"]: r["pass"] for r in brecs}
    steps = active_steps(T0); fl = floors(M.tier_steps(APP, T0))
    res = {"bench": APP, "start_state": st["start_state"], "baseline": {"pass": bs["pass"], "score": bs["score"], "pjct_per_item": bs["pjct_per_item"], "tier_calls": bs["tier_calls"], "steps": steps}, "cells": {}}

    def cell(key, T1, d, step=None):
        sm, recs = priced(d, run(d, dict(st, template=T1, tag=f"ab_{os.path.basename(d)}"))[1])
        flips = sum(1 for r in recs if r["item"] in bpass and r["pass"] != bpass[r["item"]])
        calls = [c for i in L.ITEMS if os.path.exists(f"{d}/{i.replace('/', '_')}.json") for c in (json.load(open(f"{d}/{i.replace('/', '_')}.json")).get("calls") or []) if step is None or c.get("step") == step]
        c = {"pass": sm["pass"], "score": sm["score"], "d_pass": sm["pass"] - bs["pass"], "d_score": round(sm["score"] - bs["score"], 3), "pjct_per_item": sm["pjct_per_item"],
             "d_pjct": round(sm["pjct_per_item"] - bs["pjct_per_item"], 2), "flips": flips, "step_calls": len(calls),
             "step_out_mean": round(sum(x["out"] for x in calls) / max(1, len(calls)), 1), "step_in_mean": round(sum(x["in"] for x in calls) / max(1, len(calls)), 1),
             "step_len_finish": sum(1 for x in calls if x.get("finish") == "length") if step else 0, "mean_wall_idle": sm["mean_wall"]}
        res["cells"][key] = c; L.log("tier_ab", APP, key, json.dumps(c)); return c

    for s in steps:
        for tier in ("S", "M"):
            if T0[s]["tier"] == tier: continue
            T1 = copy.deepcopy(T0); T1[s]["tier"] = tier
            if tier == "S" and T1[s].get("max_tokens") is None: T1[s]["max_tokens"] = fl[s]
            c = cell(f"{s}:{tier}", T1, f"{RUNS}/tier_ab/{s}_{tier}", step=s)
            c.update({"step": s, "tier": tier, "base_tier": T0[s]["tier"], "cap": T1[s].get("max_tokens")})
    for name, edits in FORMS.get(APP, []):
        T1 = copy.deepcopy(T0)
        for stp, ch in edits.items():
            if stp in T1 and isinstance(T1[stp], dict):
                for k, v in ch.items():
                    if k in ("default", "enabled") and k not in T1[stp]: continue
                    T1[stp][k] = v
                if T1[stp].get("tier") == "S" and T1[stp].get("max_tokens") is None: T1[stp]["max_tokens"] = fl.get(stp, FLOOR_MIN)
        c = cell(f"form:{name}", T1, f"{RUNS}/tier_ab/form_{name}")
        c.update({"step": f"FORM {name}", "tier": json.dumps({k: v.get("tier") for k, v in edits.items()}), "base_tier": "-", "cap": "-"})
    json.dump(res, open(f"{RUNS}/tier_ab.json", "w"), indent=1)
    n = len(L.ITEMS)
    out = [f"baseline (start state, static, all steps as in the template): pass {bs['pass']}/{n}" + ("" if L.BINARY else f", score {bs['score']}")
           + f", predicted online JCT {bs['pjct_per_item']} s/task, tier calls {json.dumps(bs['tier_calls'])}",
           "| step | template tier | tried tier | pass (delta) | score (delta) | tasks flipped | predicted JCT s/task (delta) | step out tok/call | step prompt tok/call | finish=length | cap |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"].values():
        out.append(f"| {c['step']} | {c['base_tier']} | {c['tier']} | {c['pass']} ({c['d_pass']:+d}) | {c['score']} ({c['d_score']:+.3f}) | {c['flips']} | {c['pjct_per_item']} ({c['d_pjct']:+.1f}) | "
                   f"{c['step_out_mean']} | {c['step_in_mean']} | {c['step_len_finish']}/{c['step_calls']} | {c['cap']} |")
    open(f"{RUNS}/tier_ab.md", "w").write("\n".join(out)); print("\n".join(out))


if __name__ == "__main__":
    cmd = sys.argv[2] if len(sys.argv) > 2 else ""
    if cmd not in ("r0", "cells", "all"): raise SystemExit("usage: measure.py <app> r0|cells|all")
    if cmd in ("r0", "all"): r0()
    if cmd in ("cells", "all"): cells()
