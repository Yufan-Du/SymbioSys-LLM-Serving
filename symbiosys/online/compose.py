#!/usr/bin/env python3
"""SymbioSys online runtime (the deployed system): run one task with the learned experience and the live serving state.

The Stage I workflow and principles (SYMBIOSYS_STATE) and the Stage II experience (SYMBIOSYS_S2_STATE, SYMBIOSYS_GUIDE,
capability table) are read once; per task the LLM composer receives the class-based serving-state table (state_table.py),
the guide and the capability table, and places every step on a model pool, sets output caps and verification. A move to a
smaller class is accepted only where the capability table allows it (a generate/answer step moved without a verification
step is reverted). The non-LLM executor (symbiosys/stage1/executor.py) then runs the plan.
usage: compose.py <app> <task_id> <out_json>   (normally invoked through run_one.sh)"""
import asyncio, hashlib, json, os, re, sys, time
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)
for _k in ("SYMBIOSYS_S2_STATE", "SYMBIOSYS_STATE", "SYMBIOSYS_S2_PRICE_TABLE_FILE", "SYMBIOSYS_GUIDE", "SYMBIOSYS_POOL_CLASSMAP", "SYMBIOSYS_S2_CAPABILITY"):
    if os.environ.get(_k): os.environ[_k] = os.path.abspath(os.environ[_k])
HOME = os.path.expanduser("~"); S2DIR = os.path.dirname(os.path.abspath(__file__)); V2 = os.environ.get("SYMBIOSYS_STAGE1_DIR") or f"{ROOT}/symbiosys/stage1"
sys.path.insert(0, f"{ROOT}/symbiosys/stage2"); sys.path.insert(0, S2DIR); sys.path.insert(0, V2)
if os.environ.get("SYMBIOSYS_POOL_STATUS_URL"): os.environ["SYMBIOSYS_S2_STATUS_URL"] = os.environ["SYMBIOSYS_POOL_STATUS_URL"]
import serving_state as PT
import executor as RC
import model_choice as S3
import state_table as TV
import info_filter as IF
M = RC.M
POOLS = S3.pools_env(); _refs0 = PT.idle_refs(); PT.POOLS = tuple(POOLS)
for _p in POOLS:
    _b = _p[0]
    if _p not in PT.POOL_DESC: PT.POOL_DESC[_p] = {**PT.POOL_DESC.get(_b, {"model": "?", "gpus": 0}), "virtual_of": _b}
    if _p not in PT.PF_CAP_TOK_S: PT.PF_CAP_TOK_S[_p] = PT.PF_CAP_TOK_S.get(_b, 25000.0)
    if _p not in PT.DEFAULT_IDLE: PT.DEFAULT_IDLE[_p] = dict(PT.DEFAULT_IDLE.get(_b, {"s_per_tok": 0.005, "ttft_s": 0.3}))
REFS = dict(_refs0); REFS_INHERITED = []
for _p in POOLS:
    if _p not in REFS: REFS[_p] = dict(REFS[_p[0]]); REFS_INHERITED.append(_p)
PT.idle_refs = lambda path=PT.IDLE_REFS_FILE: REFS
if os.environ.get('SYMBIOSYS_S2_IDLE_REFS') and os.path.exists(os.environ['SYMBIOSYS_S2_IDLE_REFS']):
    try:
        _d = json.load(open(os.environ['SYMBIOSYS_S2_IDLE_REFS']))
        for _p in POOLS:
            if _p in _d: REFS[_p] = _d[_p]; REFS_INHERITED = [x for x in REFS_INHERITED if x != _p]
    except Exception: pass
if os.environ.get("SYMBIOSYS_TIER_PORTS"):
    for kv in os.environ["SYMBIOSYS_TIER_PORTS"].split(","):
        if ":" in kv: _t, _port = kv.split(":", 1); RC.TI.TIER_PORTS_THINK0[_t.strip()] = int(_port)
    assert set(POOLS) <= set(RC.TI.TIER_PORTS_THINK0), ("every pool needs a tier port", POOLS, RC.TI.TIER_PORTS_THINK0)
CLASSMAP = S3.load_classmap(POOLS)
POOL2CLASS = {v: k for k, v in CLASSMAP.items()}
TABLE_K = int(os.environ.get("SYMBIOSYS_TABLE_K", str(len(CLASSMAP)))); assert TABLE_K == len(CLASSMAP), ("SYMBIOSYS_TABLE_K must equal the classmap size", TABLE_K, CLASSMAP)
GUIDE_PATH = os.environ.get("SYMBIOSYS_GUIDE") or os.path.join(S2DIR, "guide_v2.md")
GUIDE_TEXT = open(GUIDE_PATH, encoding="utf-8").read(); GUIDE_MD5 = hashlib.md5(GUIDE_TEXT.encode()).hexdigest()
COMPOSER_ROLE = {"role": "composer", "template_class": "large", "movable": True, "variant": False, "capable": {"small": "ok_with_check", "mid": "ok"},
                 "tokens": {c: {"in": 4200, "out": 150} for c in ("small", "mid", "large")}, "move_cap": {}, "slow_cap": {}}
def class_of(pool): return TV.class_name(POOL2CLASS.get(pool, pool))

POLICY_ON = os.environ.get("SYMBIOSYS_S2_POLICY", "on").lower() != "off"
S2 = json.load(open(os.environ["SYMBIOSYS_S2_STATE"])) if (POLICY_ON and os.environ.get("SYMBIOSYS_S2_STATE")) else None
STEPS = []
PLAN = {}
TRAJ_S2 = {}

S2_COMPOSER_PROMPT = """You are the flow composer of an agent for {kind}. For the task below decide which steps of the flow to run, with which
parameters, and WHICH MODEL TIER CLASS (named in the price table rows) serves each step, given the CURRENT SERVING PRICES. Quality first: never drop a step the task
needs and never move a step to a weaker tier when the guide says it loses quality. Latency second: avoid pools that are slowed down when
another pool can do the step at the same quality. Steps marked NOT AVAILABLE must stay off.

{template}

CURRENT SERVING PRICES (live telemetry; identical for every task at this moment; 1.0x = idle speed):
{price_table}

HOW TO READ THE PRICES AND ACT (learned guide):
{guide}

CONDITIONAL RULES for this benchmark (apply the rules whose conditions match this task and these prices; otherwise keep the defaults):
{rules}

Extra information for a step moved to a smaller class: set "<step>_info" to 2-6 concrete lines (sub-goals, constraints, output format); it is prepended to that step's prompt. Verification: "review": true with "review_tier" on a larger class, or test_loops >= 1 for code.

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
        extra.append(f'"{s}_info": "<extra information for a smaller class, optional>"')
        if s in variants:
            extra.append(f'"{s}_prompt_variant": "default"|"detailed_sm"')
    extra.append('"load_band_used": "<the band you acted on, e.g. L offload more>"')
    base = base.replace('"S"|"M"|"L"', "|".join(f'"{TV.class_name(c)}"' for c in CLASSMAP))
    return base.replace(', "matched_rules"', ", " + ", ".join(extra) + ', "matched_rules"', 1)


def artefact(name, default=""):
    a = ((S2 or {}).get("artefacts") or {}).get(name)
    return (a.get("text") if isinstance(a, dict) else a) or default


async def compose_s2(bench, task, T, exp, feats, LF, traj):
    """replaces executor.compose when the policy is on"""
    global QUESTION; QUESTION = IF.question_of(task)
    spec_text = artefact("price_table_spec"); guide = GUIDE_TEXT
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
    step_caps = [(s, POOL2CLASS.get(M.step_tier(T, s), "large"), {c: capable(bench, s, CLASSMAP[c]) for c in CLASSMAP if S3.base_class(c) != POOL2CLASS.get(M.step_tier(T, s), "large")})
                 for s in M.tier_steps(bench, T) if s != "composer" and s in T]
    crow = TV.class_rows(rows, CLASSMAP, REFS); table = TV.render(crow, step_caps); real_table = table
    lg = next((r for r in crow if r["class"] == "largest"), crow[0] if crow else {})
    TRAJ_S2["table_state_at_compose"] = {"rel_price": lg.get("rel_price"), "in_flight": lg.get("in_flight"), "waiting": lg.get("waiting"), "headroom": lg.get("headroom"), "band": lg.get("band"),
                                        "congested": bool((lg.get("rel_price") or 0) >= CONGESTED_REL_PRICE), "rule": f"rel_price>={CONGESTED_REL_PRICE}", "grade": ("all" if (lg.get("rel_price") or 0) > 10.0 else "short" if (lg.get("rel_price") or 0) >= CONGESTED_REL_PRICE else "none")}
    TRAJ_S2["table_v2_rows"] = crow; TRAJ_S2["table_k"] = len(crow); TRAJ_S2["guide_md5"] = GUIDE_MD5; TRAJ_S2["guide_path"] = GUIDE_PATH; TRAJ_S2["classmap"] = CLASSMAP; TRAJ_S2["pools"] = list(POOLS)
    assert not any(tok in table.split("|") for tok in (" S ", " M ", " L ")), "pool name leaked into the class table"
    pref = str((S2 or {}).get("composer_tier", "S")).upper()[:1]; bands = snap.get("band") or {}; sl = snap.get("slowdown") or {}
    snap_c = {"slowdown": snap.get("slowdown"), "band": snap.get("band")}
    dc = S3.choose_step(COMPOSER_ROLE, REFS, CLASSMAP, snap_c, {}, False, margin=0.0, ok_with_check=os.environ.get("SYMBIOSYS_POOL_OK_WITH_CHECK", "require"))
    ct = dc["chosen_pool"]; dc["snapshot"] = snap_c; TRAJ_S2["composer_choice"] = dc
    dearest = max(((p, (snap.get("slowdown") or {}).get(p) or 1.0) for p in PT.POOLS), key=lambda x: x[1])[0]
    TRAJ_S2["composer_dearest_pool"] = dearest; TRAJ_S2["composer_off_dearest"] = (ct != dearest)
    T["composer"]["tier"] = ct; T["composer"]["max_tokens"] = int(os.environ.get("SYMBIOSYS_COMPOSER_CAP") or (S2 or {}).get("composer_max_tokens", 1024))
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
    TRAJ_S2["composer_raw"] = str(txt)[:6000]; TRAJ_S2["composer_prompt_md5"] = hashlib.md5(prompt.encode()).hexdigest(); TRAJ_S2["composer_prompt_chars"] = len(prompt)
    d = class_tiers_to_pools(bench, T, d)
    p, ok = M.coerce_params(bench, T, d)
    if ok:
        for s in M.tier_steps(bench, T):
            v = d.get(f"{s}_tier")
            if isinstance(v, str) and v in CLASSMAP.values() and s != "composer": p[f"{s}_tier"] = v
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
                tcap = (orig.get(s) or {}).get("max_tokens"); want_cap = int(max(256, min(32768, int(mt))))
                if dec["tiers"][s] != M.step_tier(T, s):
                    if tcap and want_cap > int(tcap): want_cap = int(tcap)
                    T[s]["max_tokens"] = want_cap; dec["caps"][s] = want_cap
                else:
                    dec.setdefault("cap_overridden", {})[s] = {"composer": int(mt), "enforced": tcap, "reason": "unmoved step keeps the template cap"}
            info = d.get(f"{s}_info")
            if isinstance(info, str) and info.strip() and dec["tiers"][s] != M.step_tier(T, s) and T[s].get("prompt") is not None:
                info_clean = info.replace("{", "(").replace("}", ")").strip()[:1200]
                kept, stripped, novel = IF.sanitize(info_clean, QUESTION)
                dec.setdefault("info_raw", {})[s] = info_clean; dec.setdefault("info_filter", {})[s] = {"stripped_segments": len(stripped), "novel_tokens": novel[:12], "kept_chars": len(kept), "raw_chars": len(info_clean)}
                if kept:
                    T[s]["prompt"] = "ADDITIONAL GUIDANCE FOR THIS STEP (sub-goals, constraints, output format):\n" + kept + "\n\n" + T[s]["prompt"]; dec.setdefault("info", {})[s] = kept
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
            acc = "check" if has_check else ("info" if s in (dec.get("info") or {}) else "none")
            stype = STEP_TYPE.get(s, "other"); fam_smaller = SIZE_RANK.get(S3.base_class(POOL2CLASS.get(t, "large")), 0) > SIZE_RANK.get(S3.base_class(POOL2CLASS.get(t0, "large")), 0)
            fam_revert = fam_smaller and stype in ("answer", "generation") and acc != "check"
            if fam_revert: v = v + "+principle2:no_verification"
            carried = ((dec.get("info_filter") or {}).get(s) or {}).get("stripped_segments", 0) > 0
            if carried and stype in ("answer", "generation"): fam_revert = True; v = v + "+info_carries_content"
            if v == "no" or fam_revert or (v.split("+")[0] in ("ok_with_check", "unknown") and acc == "none"):
                dec["tiers"][s] = t0; p[f"{s}_tier"] = t0
                restored = {"prompt": False, "cap": False}
                if s in orig and isinstance(T.get(s), dict):
                    if T[s].get("prompt") != orig[s]["prompt"]: T[s]["prompt"] = orig[s]["prompt"]; restored["prompt"] = True
                    if T[s].get("max_tokens") != orig[s]["max_tokens"]: T[s]["max_tokens"] = orig[s]["max_tokens"]; restored["cap"] = True
                dec["variants"].pop(s, None); dec["caps"].pop(s, None); (dec.get("info") or {}).pop(s, None)
                if s in (dec.get("info_filter") or {}): dec["info_filter"][s]["applied"] = False
                dec["reversions"].append({"step": s, "decided": t, "verdict": v, "reverted_to": t0, "has_check": has_check, "accompaniment": acc, "restored": restored,
                                          "step_identical_to_template": (T[s].get("prompt") == orig[s]["prompt"] and T[s].get("max_tokens") == orig[s]["max_tokens"]) if s in orig else None})
    if ok:
        for s in list(dec["tiers"]):
            t0 = M.step_tier(T, s); t = dec["tiers"][s]
            if t == t0: continue
            if t in ("S", "M", "L") and t0 in ("S", "M", "L"): smaller = SIZE_RANK.get(S3.base_class(POOL2CLASS.get(t, "large")), 0) > SIZE_RANK.get(S3.base_class(POOL2CLASS.get(t0, "large")), 0)
            else: smaller = SIZE_RANK.get(S3.base_class(POOL2CLASS.get(t, "large")), 0) > SIZE_RANK.get(S3.base_class(POOL2CLASS.get(t0, "large")), 0)
            rev_tier = dec["tiers"].get("review") or M.step_tier(T, "review") if isinstance(T.get("review"), dict) else None
            verification = bool(p.get("review")) and s != "review" and SIZE_RANK.get(S3.base_class(POOL2CLASS.get(rev_tier or "L", "large")), 0) < SIZE_RANK.get(S3.base_class(POOL2CLASS.get(t, "large")), 0) or (M.family(bench) == "code" and int(p.get("test_loops") or 0) > 0 and s != "test")
            info = s in (dec.get("info") or {}); stype = STEP_TYPE.get(s, "other")
            required = "verification" if stype in ("generation", "answer") else "either"
            compliant = (not smaller) or (verification if required == "verification" else info if required == "info" else (verification or info))
            if stype == "summary" and smaller and S3.base_class(POOL2CLASS.get(t, "large")) == "small": compliant = False
            dec.setdefault("moves", []).append({"step": s, "from": class_of(t0), "to": class_of(t), "smaller": smaller, "step_type": stype, "required": required, "verification": bool(verification), "info": info, "accompaniment": ("check" if verification else "info" if info else "none"), "capable_verdict": capable(bench, s, t), "compliant": bool(compliant)})
    dec["cf_plan"] = TRAJ_S2.get("cf_plan"); dec["repeat_plan"] = TRAJ_S2.get("repeat_plan"); dec["composer_tier"] = ct; dec["composer_class"] = class_of(ct)
    TRAJ_S2["decisions"] = dec; PLAN.clear(); PLAN.update(p)
    traj["plan"] = p
    return p


QUESTION = ""
CONGESTED_REL_PRICE = 6.0
SIZE_RANK = {"large": 0, "mid": 1, "small": 2}
STEP_TYPE = {"generate": "generation", "answer": "answer", "ensemble": "answer", "decompose": "decompose", "plan": "plan", "digest": "summary", "gather": "other", "review": "other", "test": "other", "recall": "other", "extra_actions": "other"}
CLASS2POOL_NAME = None
def class_tiers_to_pools(bench, T, d):
    """composer output names tiers by CLASS ("largest"/"mid"/"small"[/_slow]); map to pools via the classmap. Unknown names -> template tier. Pure."""
    global CLASS2POOL_NAME
    if CLASS2POOL_NAME is None: CLASS2POOL_NAME = {TV.class_name(c): p for c, p in CLASSMAP.items()}; CLASS2POOL_NAME.update({"large": CLASSMAP.get("large", "L")})
    if not isinstance(d, dict): return d
    for s in M.tier_steps(bench, T):
        k = f"{s}_tier"; v = d.get(k)
        if v is None: continue
        vs = str(v).strip().lower()
        d[k] = CLASS2POOL_NAME.get(vs) or (vs.upper() if vs.upper() in CLASSMAP.values() else M.step_tier(T, s))
    return d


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
    tier = CLASSMAP.get(S3.base_class(POOL2CLASS.get(tier, "large")), tier)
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
           "meta": {"system": "symbiosys_dry", "traj": traj, "s2_state_md5": hashlib.md5(open(os.environ["SYMBIOSYS_S2_STATE"], "rb").read()).hexdigest() if S2 else None,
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
        meta["s2"] = {"policy": "on" if POLICY_ON else "off", "online": {"guide_md5": GUIDE_MD5, "guide_path": GUIDE_PATH, "table_k": TABLE_K, "classmap": CLASSMAP, "pools": list(POOLS), "capability_md5": hashlib.md5(open(os.environ.get("SYMBIOSYS_S2_CAPABILITY", os.path.join(S2DIR, "tools", "capability_table.json")), "rb").read()).hexdigest()}, "s2_state_md5": hashlib.md5(open(os.environ["SYMBIOSYS_S2_STATE"], "rb").read()).hexdigest() if S2 else None,
                      "artefact_md5": {k: (v.get("md5") if isinstance(v, dict) else None) for k, v in ((S2 or {}).get("artefacts") or {}).items() if isinstance(v, dict)},
                      "price_table_file": os.environ.get("SYMBIOSYS_S2_PRICE_TABLE_FILE"), "synth_cond": os.environ.get("SYMBIOSYS_S2_SYNTH_COND")}
        meta["s2"]["online"]["table_state_at_compose"] = ((meta.get("traj") or {}).get("s2") or {}).get("table_state_at_compose")
        try:
            import re as _re
            _n = lambda x: " ".join(_re.sub(r"[^a-z0-9 ]", " ", str(x or "").lower()).split())
            ans = _n(d.get("answer_text")); dec = ((meta.get("traj") or {}).get("s2") or {}).get("decisions") or {}
            meta["s2"]["online"]["info_leak"] = {s: {"raw": bool(ans) and len(ans) >= 3 and ans in _n(r), "sanitized": bool(ans) and len(ans) >= 3 and ans in _n((dec.get("info") or {}).get(s, ""))} for s, r in (dec.get("info_raw") or {}).items()}
        except Exception as e:
            meta["s2"]["online"]["info_leak_error"] = repr(e)[:80]
        if not POLICY_ON:
            (meta.get("traj") or {}).setdefault("s2", {"policy": "off", "steps": STEPS})
        json.dump(d, open(out, "w"), indent=1)
    except Exception as e:
        print("s2 meta stamp failed:", repr(e)[:200], file=sys.stderr)
