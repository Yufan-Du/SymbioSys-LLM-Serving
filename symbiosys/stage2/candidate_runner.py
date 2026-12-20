#!/usr/bin/env python3
"""Stage II candidate runner: run one task with the Stage I executor plus a candidate serving experience.
 (a) policy: the composer call receives the live serving-state table and the learned guidelines and decides per-step model
     pools and the existing menu levers (verification on/off, dropping or merging a redundant step, per-step output caps,
     the detailed prompt variant for smaller pools);
 (b) telemetry per step: served pool, pool slowdown at dispatch, tokens, latency -> meta.traj.s2;
 (c) policy off (SYMBIOSYS_S2_POLICY=off): the Stage I composer on L and every step on L, with the same telemetry.
usage: candidate_runner.py <app> <task_id> <out_json>   (normally invoked through run_candidate.sh)
env: SYMBIOSYS_STATE (Stage I state), SYMBIOSYS_S2_STATE (Stage II state, stage2_state.py), SYMBIOSYS_S2_POLICY on|off;
     SYMBIOSYS_S2_PRICE_TABLE_FILE / SYMBIOSYS_S2_SYNTH_COND = synthetic serving state (tests); SYMBIOSYS_S2_DRY=1 = build the
     prompt and parse a canned decision without any model call."""
import asyncio, hashlib, json, os, re, sys, time
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)
for _k in ("SYMBIOSYS_S2_STATE", "SYMBIOSYS_STATE", "SYMBIOSYS_S2_PRICE_TABLE_FILE"):
    if os.environ.get(_k): os.environ[_k] = os.path.abspath(os.environ[_k])
HOME = os.path.expanduser("~"); S2DIR = os.path.dirname(os.path.abspath(__file__)); V2 = os.environ.get("SYMBIOSYS_STAGE1_DIR") or f"{ROOT}/symbiosys/stage1"
sys.path.insert(0, S2DIR); sys.path.insert(0, V2)
import serving_state as PT
import executor as RC
M = RC.M

POLICY_ON = os.environ.get("SYMBIOSYS_S2_POLICY", "on").lower() != "off"
S2 = json.load(open(os.environ["SYMBIOSYS_S2_STATE"])) if (POLICY_ON and os.environ.get("SYMBIOSYS_S2_STATE")) else None
STEPS = []
PLAN = {}
TRAJ_S2 = {}

S2_COMPOSER_PROMPT = """You are the flow composer of an agent for {kind}. For the task below decide which steps of the flow to run, with which
parameters, and WHICH MODEL TIER (S / M / L) serves each step, given the CURRENT SERVING PRICES. Quality first: never drop a step the task
needs and never move a step to a weaker tier when the guide says it loses quality. Latency second: avoid pools that are slowed down when
another pool can do the step at the same quality. Steps marked NOT AVAILABLE must stay off.

{template}

CURRENT SERVING PRICES (live telemetry; identical for every task at this moment; 1.0x = idle speed):
{price_table}

HOW TO READ THE PRICES AND ACT (learned guide):
{guide}

CONDITIONAL RULES for this benchmark (apply the rules whose conditions match this task and these prices; otherwise keep the defaults):
{rules}

Detailed prompt variants exist for delegating these steps to S/M (set "<step>_prompt_variant": "detailed_sm" to use one): {variants}

Observable facts about this task: {features}

TASK:
{task}

Output ONLY a JSON object, no other text:
{schema}"""


def s2_schema(bench, T, variants):
    base = M.params_schema(bench, T)
    extra = []
    for s in M.tier_steps(bench, T):
        if s == "composer":
            continue
        extra.append(f'"{s}_max_tokens": <int cap, optional>')
        if s in variants:
            extra.append(f'"{s}_prompt_variant": "default"|"detailed_sm"')
    extra.append('"load_band_used": "<the band you acted on, e.g. L offload more>"')
    return base.replace(', "matched_rules"', ", " + ", ".join(extra) + ', "matched_rules"', 1)


def artefact(name, default=""):
    a = ((S2 or {}).get("artefacts") or {}).get(name)
    return (a.get("text") if isinstance(a, dict) else a) or default


async def compose_s2(bench, task, T, exp, feats, LF, traj):
    """replaces executor.compose when the policy is on"""
    spec_text = artefact("price_table_spec"); guide = artefact("interpretation_guide", "(no guide yet)")
    rules = (((S2 or {}).get("artefacts") or {}).get("rules") or {}).get(bench) or "(none yet)"
    variants = ((((S2 or {}).get("artefacts") or {}).get("prompt_variants") or {}).get(bench) or {})
    variants = {k: v for k, v in variants.items() if isinstance(v, str) and v.strip() and k in T}
    if os.environ.get("SYMBIOSYS_S2_GUIDE_OFF"):
        guide = "(no guide: read the table and decide yourself)"; rules = "(none)"
    spec = PT.load_spec(spec_text)
    steps_for_hints = [(s, M.step_tier(T, s)) for s in M.tier_steps(bench, T) if s != "composer" and s in T] if spec.get("presentation") == "step_hints" else None
    real_table, rows, snap = PT.get_table(spec_text, synthetic_file=os.environ.get("SYMBIOSYS_S2_PRICE_TABLE_FILE") or None, synthetic_cond=os.environ.get("SYMBIOSYS_S2_SYNTH_COND") or None, steps=steps_for_hints)
    shown_cond = os.environ.get("SYMBIOSYS_S2_COMPOSER_TABLE") or None
    table = PT.get_table(spec_text, synthetic_cond=shown_cond, steps=steps_for_hints)[0] if shown_cond else real_table
    idle_table = PT.get_table(spec_text, synthetic_cond="idle", steps=steps_for_hints)[0]
    pref = str((S2 or {}).get("composer_tier", "S")).upper()[:1]; bands = snap.get("band") or {}; sl = snap.get("slowdown") or {}
    inf = {p: (snap.get(p, {}) or {}).get("gw_inflight") if isinstance(snap.get(p), dict) else None for p in ("S", "M")}
    inf = {p: (v if v is not None else 0) for p, v in inf.items()}
    ct = pref if inf[pref] <= inf["M" if pref == "S" else "S"] else ("M" if pref == "S" else "S")
    T["composer"]["tier"] = ct; T["composer"]["max_tokens"] = int((S2 or {}).get("composer_max_tokens", 1024))
    TRAJ_S2.update({"policy": "on", "price_table": table, "price_table_real": (real_table if shown_cond else None), "composer_table": shown_cond or "live", "composer_pref": pref, "snapshot": {"slowdown": snap.get("slowdown"), "band": snap.get("band"), "in_flight": {p: snap.get(p, {}).get("gw_inflight") for p in PT.POOLS},
                                                                          "elastic_awake": {p: snap.get(p, {}).get("elastic_awake") for p in PT.POOLS}, "t": snap.get("t"), "own_calls": snap.get("own_calls")},
                    "composer_tier": ct, "artefact_md5": {k: (v.get("md5") if isinstance(v, dict) else None) for k, v in ((S2 or {}).get("artefacts") or {}).items() if k in ("price_table_spec", "interpretation_guide")},
                    "steps": STEPS})
    TRAJ_S2["presentation"] = {k: spec.get(k) for k in ("presentation", "verbosity", "idle_column", "order", "format")}; TRAJ_S2["guide_off"] = bool(os.environ.get("SYMBIOSYS_S2_GUIDE_OFF")); TRAJ_S2["synth_cond"] = os.environ.get("SYMBIOSYS_S2_SYNTH_COND")
    traj["s2"] = TRAJ_S2; traj["features"] = feats
    def mk_prompt(tbl):
        pr = S2_COMPOSER_PROMPT.format(kind=M.MENU[M.family(bench)]["task_kind"], template=M.render_template_for_composer(bench, T, exp), price_table=tbl, guide=guide.strip()[:7000],
                                       rules=str(rules).strip()[:3000], variants=(", ".join(sorted(variants)) or "none"), features=json.dumps(feats), task=task, schema=s2_schema(bench, T, variants))
        if spec.get("order") == "guide_first":
            a = pr.find("CURRENT SERVING PRICES"); b = pr.find("HOW TO READ THE PRICES"); c = pr.find("CONDITIONAL RULES")
            if 0 < a < b < c: pr = pr[:a] + pr[b:c] + pr[a:b] + pr[c:]
        return pr
    prompt = mk_prompt(table)

    def parse_plan(txt):
        d = RC.parse_json_obj(txt); pp, ok = M.coerce_params(bench, T, d)
        tiers = {s: (pp.get(f"{s}_tier") or M.step_tier(T, s)) for s in M.tier_steps(bench, T) if s != "composer"} if ok else {}
        caps = {s: int(d.get(f"{s}_max_tokens")) for s in tiers if ok and isinstance(d.get(f"{s}_max_tokens"), (int, float)) and d.get(f"{s}_max_tokens")}
        vars_ = [s for s in tiers if ok and s in variants and (d.get(f"{s}_prompt_variant") == "detailed_sm" or (tiers[s] in ("S", "M") and d.get(f"{s}_prompt_variant") != "default"))]
        return {"parsed": ok, "params": {k: v for k, v in pp.items() if not k.endswith("_tier") and k not in ("parsed",)}, "tiers": tiers, "caps": caps, "variants": vars_,
                "reason": str(d.get("reason", ""))[:300] if ok else None, "band_used": str(d.get("load_band_used", ""))[:80] if ok else None}
    if os.environ.get("SYMBIOSYS_FORCE_DEFAULTS"):
        p = M.defaults(bench, T); p["parsed"] = True; p["reason"] = "forced template defaults (policy table recorded, no composer call)"
        traj["plan"] = p; return p
    if os.environ.get("SYMBIOSYS_S2_DRY"):
        bands = snap.get("band") or {}; sl = snap.get("slowdown") or {}
        normal = sorted([p for p in PT.POOLS if bands.get(p) == "normal"], key=lambda p: sl.get(p) or 9)
        dec0 = {**M.defaults(bench, T), "load_band_used": "dry"}
        for s in M.tier_steps(bench, T):
            if s == "composer" or s not in T: continue
            t0 = M.step_tier(T, s)
            if bands.get(t0) in ("consider offloading", "offload more") and normal and s in ("gather", "decompose", "digest", "review", "ensemble", "test", "extra_actions", "recall"):
                dec0[f"{s}_tier"] = normal[0]; dec0["reason"] = f"{t0} pool is {bands.get(t0)}; short steps moved to {normal[0]}"
        if os.environ.get("SYMBIOSYS_S2_GUIDE_OFF"): dec0 = {**M.defaults(bench, T), "load_band_used": "no guide"}
        txt = os.environ.get("SYMBIOSYS_S2_DRY_DECISION") or json.dumps(dec0)
        TRAJ_S2["composer_prompt_chars"] = len(prompt); TRAJ_S2["composer_prompt"] = prompt
    else:
        llm = LF("composer")
        n0 = len(RC.AL.CALL_LOG)
        txt = await RC.tagged("composer", T, lambda: llm(prompt))
        ledger_own(ct, n0)
        if os.environ.get("SYMBIOSYS_S2_CF", "1") == "1" and shown_cond is None:
            try:
                n1 = len(RC.AL.CALL_LOG); TRAJ_S2["cf_plan"] = parse_plan(await RC.tagged("composer_cf", T, lambda: llm(mk_prompt(idle_table)))); ledger_own(ct, n1)
            except Exception as e:
                TRAJ_S2["cf_plan"] = {"parsed": False, "error": repr(e)[:120]}
        if os.environ.get("SYMBIOSYS_S2_CF_REPEAT", "1") == "1":
            try:
                n2 = len(RC.AL.CALL_LOG); TRAJ_S2["repeat_plan"] = parse_plan(await RC.tagged("composer_rep", T, lambda: llm(prompt))); ledger_own(ct, n2)
            except Exception as e:
                TRAJ_S2["repeat_plan"] = {"parsed": False, "error": repr(e)[:120]}
    if os.environ.get("SYMBIOSYS_S2_DRY"):
        TRAJ_S2["cf_plan"] = parse_plan(json.dumps({**M.defaults(bench, T), "load_band_used": "dry-idle"}))
        TRAJ_S2["repeat_plan"] = parse_plan(txt)
    d = RC.parse_json_obj(txt)
    p, ok = M.coerce_params(bench, T, d)
    p["parsed"] = ok
    dec = {"tiers": {}, "caps": {}, "variants": {}, "band_used": None, "reason": None}
    orig = {s: {"prompt": (T[s] or {}).get("prompt"), "max_tokens": (T[s] or {}).get("max_tokens")} for s in M.tier_steps(bench, T) if s != "composer" and isinstance(T.get(s), dict)}
    if ok:
        p["matched_rules"] = d.get("matched_rules", []); p["reason"] = str(d.get("reason", ""))[:300]; dec["band_used"] = str(d.get("load_band_used", ""))[:80]; dec["reason"] = p["reason"]
        for s in M.tier_steps(bench, T):
            if s == "composer":
                continue
            dec["tiers"][s] = p.get(f"{s}_tier") or M.step_tier(T, s)
            mt = d.get(f"{s}_max_tokens")
            if isinstance(mt, (int, float)) and mt:
                T[s]["max_tokens"] = int(max(256, min(32768, int(mt)))); dec["caps"][s] = T[s]["max_tokens"]
            want = d.get(f"{s}_prompt_variant")
            auto = os.environ.get("SYMBIOSYS_S2_AUTO_VARIANT", "1") == "1" and dec["tiers"][s] in ("S", "M") and want not in ("default",)
            if s in variants and (want == "detailed_sm" or auto) and T[s].get("prompt") is not None:
                T[s]["prompt"] = variants[s][:8000]; dec["variants"][s] = "detailed_sm" + ("" if want == "detailed_sm" else " (auto: S/M tier)")
    else:
        dec["tiers"] = {s: M.step_tier(T, s) for s in M.tier_steps(bench, T) if s != "composer"}
    dec["reversions"] = []; dec["capable_enforced"] = os.environ.get("SYMBIOSYS_S2_CAPABLE", "1") == "1"
    if ok and dec["capable_enforced"]:
        has_check = bool(p.get("review")) or (M.family(bench) == "code" and int(p.get("test_loops") or 0) > 0)
        for s in list(dec["tiers"]):
            t = dec["tiers"][s]; t0 = M.step_tier(T, s)
            if t == t0: continue
            v = capable(bench, s, t)
            if v == "no" or (v in ("ok_with_check", "unknown") and not has_check):
                dec["tiers"][s] = t0; p[f"{s}_tier"] = t0
                restored = {"prompt": False, "cap": False}
                if s in orig and isinstance(T.get(s), dict):
                    if T[s].get("prompt") != orig[s]["prompt"]: T[s]["prompt"] = orig[s]["prompt"]; restored["prompt"] = True
                    if T[s].get("max_tokens") != orig[s]["max_tokens"]: T[s]["max_tokens"] = orig[s]["max_tokens"]; restored["cap"] = True
                dec["variants"].pop(s, None); dec["caps"].pop(s, None)
                dec["reversions"].append({"step": s, "decided": t, "verdict": v, "reverted_to": t0, "has_check": has_check, "restored": restored,
                                          "step_identical_to_template": (T[s].get("prompt") == orig[s]["prompt"] and T[s].get("max_tokens") == orig[s]["max_tokens"]) if s in orig else None})
    dec["cf_plan"] = TRAJ_S2.get("cf_plan"); dec["repeat_plan"] = TRAJ_S2.get("repeat_plan"); dec["composer_tier"] = ct
    TRAJ_S2["decisions"] = dec; PLAN.clear(); PLAN.update(p)
    traj["plan"] = p
    return p


def ledger_own(pool, n0):
    """append the composer-family calls made since CALL_LOG index n0 to the own-call ledger (end time, pool, tokens) for the estimator's exclusion"""
    try:
        now = time.time()
        with open(PT.OWN_CALLS_FILE, "a") as f:
            for c in RC.AL.CALL_LOG[n0:]:
                f.write(json.dumps({"end": round(now, 3), "pool": pool, "prompt_tokens": c.get("in"), "completion_tokens": c.get("out")}) + "\n")
    except Exception as e:
        TRAJ_S2.setdefault("ledger_errors", []).append(repr(e)[:80])


_CAP = None
def capable(bench, step, tier):
    """verdict from tools/capability_table.json (T0): ok if idle A/B d_pass >= -1 and loaded net/20 >= -1; ok_with_check if the worse of the two is in [-2, -1); no otherwise; unknown when no data"""
    global _CAP
    if _CAP is None:
        _CAP = {}
        f = os.environ.get("SYMBIOSYS_S2_CAPABILITY", os.path.join(S2DIR, "tools", "capability_table.json"))
        try:
            for r in json.load(open(f))["rows"]:
                idle = re.match(r"([+-]\d+)/20", str(r["idle_ab"])); lh = re.search(r"net/20 ([+-]?\d+\.?\d*)", str(r["L_heavy"]))
                vals = [float(x) for x in ((idle.group(1),) if idle else ()) + ((lh.group(1),) if lh else ())]
                _CAP[(r["bench"], r["step"], r["tier"])] = "unknown" if not vals else ("ok" if min(vals) >= -1 else "ok_with_check" if min(vals) >= -2 else "no")
        except Exception as e:
            TRAJ_S2.setdefault("capability_errors", []).append(repr(e)[:80])
    return _CAP.get((bench, step, tier), "unknown")


_orig_tagged = RC.tagged


async def tagged_s2(step, T, coro_factory):
    """per-step telemetry around executor.tagged: planned tier, pool slowdown at dispatch (cached <= 2 s), wall, call indices"""
    try:
        snap = PT.snapshot_cached()
    except Exception as e:
        snap = {"err": repr(e)[:100]}
    tier = PLAN.get(f"{step}_tier") or M.step_tier(T, step) if M.is_tiered(T) else "L"
    if os.environ.get("SYMBIOSYS_TIER_OVERRIDE"):
        tier = os.environ["SYMBIOSYS_TIER_OVERRIDE"].strip().upper()[:1]
    t0 = time.time(); n0 = len(RC.AL.CALL_LOG)
    try:
        return await _orig_tagged(step, T, coro_factory)
    finally:
        STEPS.append({"step": step, "tier": (T["composer"]["tier"] if step.startswith("composer") else tier), "decision_only": step in ("composer_cf", "composer_rep"), "t_rel": round(t0 - T0, 3), "wall_s": round(time.time() - t0, 3), "calls": [n0, len(RC.AL.CALL_LOG)],
                      "slowdown_at_dispatch": (snap or {}).get("slowdown"), "band_at_dispatch": (snap or {}).get("band"), "in_flight_at_dispatch": (snap or {}).get("in_flight")})


T0 = time.time()
RC.tagged = tagged_s2
if POLICY_ON:
    RC.compose = compose_s2


def dry(bench, item_id, out):
    """no LLM, no GPU: load the task, build the composer prompt with the synthetic table, parse a canned decision, write the case-shaped output."""
    sys.path.insert(0, S2DIR); import stage2_common as C
    task = C.task_text(bench, item_id)
    state = json.load(open(os.environ["SYMBIOSYS_STATE"])); T, errs = M.validate_template(bench, state["template"], force_tiered=True); assert not errs, errs
    exp = state.get("experience_for_composer", state.get("experience", "")) or ""
    feats = M.task_features(bench, task, 1 if bench in M.CODE else None); traj = {}
    p = asyncio.run(compose_s2(bench, task, T, exp, feats, lambda step, plan=None: None, traj))
    res = {"bench": bench, "case_id": item_id, "status": "dry", "answer_text": "", "n_llm_calls": 0, "calls": [], "wall_s": 0.0,
           "meta": {"system": "symbiosys_stage2_dry", "traj": traj, "s2_state_md5": hashlib.md5(open(os.environ["SYMBIOSYS_S2_STATE"], "rb").read()).hexdigest() if S2 else None,
                    "template_after_policy": {s: {k: T[s].get(k) for k in ("tier", "max_tokens")} for s in M.tier_steps(bench, T) if s in T}}}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"bench": bench, "item": item_id, "parsed": p.get("parsed"), "decisions": traj["s2"].get("decisions"), "prompt_chars": traj["s2"].get("composer_prompt_chars"),
                      "table_lines": traj["s2"]["price_table"].count("\n") + 1}))


if __name__ == "__main__":
    bench, item_id, out = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
    if os.environ.get("SYMBIOSYS_S2_DRY"):
        dry(bench, item_id, out); sys.exit(0)
    os.environ.setdefault("AFLOW_CALLS_JSONL", out + ".calls.jsonl")
    if os.path.exists(os.environ["AFLOW_CALLS_JSONL"]): os.remove(os.environ["AFLOW_CALLS_JSONL"])
    RC.main(bench, item_id, out)
    try:
        d = json.load(open(out)); meta = d.setdefault("meta", {})
        meta["s2"] = {"policy": "on" if POLICY_ON else "off", "s2_state_md5": hashlib.md5(open(os.environ["SYMBIOSYS_S2_STATE"], "rb").read()).hexdigest() if S2 else None,
                      "artefact_md5": {k: (v.get("md5") if isinstance(v, dict) else None) for k, v in ((S2 or {}).get("artefacts") or {}).items() if isinstance(v, dict)},
                      "price_table_file": os.environ.get("SYMBIOSYS_S2_PRICE_TABLE_FILE"), "synth_cond": os.environ.get("SYMBIOSYS_S2_SYNTH_COND")}
        if not POLICY_ON:
            (meta.get("traj") or {}).setdefault("s2", {"policy": "off", "steps": STEPS})
        json.dump(d, open(out, "w"), indent=1)
    except Exception as e:
        print("s2 meta stamp failed:", repr(e)[:200], file=sys.stderr)
