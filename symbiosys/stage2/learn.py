#!/usr/bin/env python3
"""SymbioSys Stage II learner (offline serving-scenario learning).

A round = one background-load scenario (L-medium / L-heavy / S-busy / M-busy, alternating) held by the background load
generator (serving/load) with the elastic replicas asleep. The 20 offline items of every application are run with the
current Stage II state (policy on); the all-L baseline under the same scenario (policy off) is measured once per scenario.
The examiner reads the measured round and edits the capability knowledge and guidelines; a candidate is kept only if its
quality stays within epsilon of the reference.
usage: learn.py learn | dry | baseline <scenario> | round ... | verify"""
import json, os, random, re, shlex, subprocess, sys, time
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)
from concurrent.futures import ThreadPoolExecutor
S2DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, S2DIR)
import stage2_common as C
import stage2_state as ST
import examiner as EX
import serving_state as PT
V2 = f"{ROOT}/symbiosys/stage1"
RUNS = os.environ.get("SYMBIOSYS_S2_RUNS", f"{WORK}/runs/stage2")
TIER_AB_DIR = os.environ.get("SYMBIOSYS_TIER_AB_DIR", f"{WORK}/runs/stage1_tier_ab")
CONC = int(os.environ.get("SYMBIOSYS_S2_CONC", "6"))
MAX_ROUNDS = int(os.environ.get("SYMBIOSYS_S2_MAX_ROUNDS", "20")); PER_COND = int(os.environ.get("SYMBIOSYS_S2_PER_COND", "3"))
DRY = bool(os.environ.get("SYMBIOSYS_S2_DRY"))
LOG = f"{RUNS}/loop.log"
ORDER = ["L-heavy", "S-busy", "M-busy"]
PLAN = os.environ.get("SYMBIOSYS_S2_PLAN", "L-heavy,L-heavy,L-heavy,S-busy,M-busy").split(",")
DEADLINE = os.environ.get("SYMBIOSYS_S2_DEADLINE")
DEADLINE_HIT = []
COND = {"L-medium": ("L", 32, 2.2), "L-heavy": ("L", 64, 3.2), "S-busy": ("S", 48, 2.5), "M-busy": ("M", None, 2.5)}
STAGE1_STATES = os.environ.get("SYMBIOSYS_STAGE1_STATES", f"{ROOT}/experience")
UPTAKE_GATES = {"U1": 0.20, "U3": 0.60}
BG_CTL = os.environ.get("SYMBIOSYS_S2_BG_CTL", f"{ROOT}/serving/load/bg_ctl.sh")
def log(*a): C.log(LOG, *a)


def m_conc():
    """concurrency of the M-busy background hold (calibrated per serving stack, see serving/load)"""
    return int(os.environ.get("SYMBIOSYS_S2_M_CONC", "64"))


def m_shape():
    return "M", m_conc()


def bg_start(cond, d):
    pool, conc, target = COND[cond]; shape = pool
    if pool == "M":
        shape, conc = m_shape()
        if conc is None and not DRY:
            raise SystemExit("M-busy needs SYMBIOSYS_S2_M_CONC (calibrated M-busy concurrency)")
    stop = f"{d}/bg.stop"; logf = f"{d}/bg.jsonl"
    if DRY:
        return {"pool": pool, "conc": conc, "target": target, "pid": None, "stop": stop, "dry": True, "shape": shape}
    if os.path.exists(stop): os.remove(stop)
    hook = os.environ.get("SYMBIOSYS_S2_BG_START")
    if hook:
        cmd = hook.format(pool=pool, conc=conc, log=logf, stop=stop, tag=os.path.basename(d))
        p = subprocess.Popen(shlex.split(cmd), stdout=open(f"{d}/bg.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        log(f"BG start {cond}: {cmd} pid {p.pid}")
        return {"pool": pool, "conc": conc, "target": target, "pid": p.pid, "stop": stop, "cmd": cmd}
    tag = f"s2_{os.path.basename(os.path.dirname(d))}_{os.path.basename(d)}"
    cmd = f"bash {BG_CTL} start {pool} {conc} {tag}"
    r = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=600); open(f"{d}/bg.out", "a").write(r.stdout + r.stderr)
    m = re.search(r"BG_SPEC=(\S+)", r.stdout + r.stderr)
    if r.returncode != 0 or not m:
        raise SystemExit(f"bg_ctl start refused/failed (rc {r.returncode}): {(r.stdout + r.stderr)[-400:]}")
    log(f"BG start {cond} (shape {shape}): {cmd} -> {m.group(1)}")
    return {"pool": pool, "conc": conc, "target": target, "pid": None, "stop": stop, "cmd": cmd, "spec": m.group(1), "shape": shape}


def bg_wait_ready(bg, warm=float(os.environ.get("SYMBIOSYS_S2_BG_WARMUP_S", "150"))):
    """wait until the loaded pool's gateway slowdown is within 0.4x of the target (or warm-up elapsed); record samples"""
    t0 = time.time(); samples = []
    if bg.get("dry"):
        return {"ready_after_s": 0, "samples": [], "slowdown_at_ready": bg["target"]}
    while time.time() - t0 < warm:
        s = PT.snapshot_cached(cache_s=0.5); x = (s.get("slowdown") or {}).get(bg["pool"]); samples.append({"t": round(time.time() - t0), "slowdown": s.get("slowdown"), "el": s.get("elastic_awake")})
        if x is not None and x >= bg["target"] - 0.4 and time.time() - t0 > 45:
            break
        time.sleep(5)
    return {"ready_after_s": round(time.time() - t0), "samples": samples[-6:], "slowdown_at_ready": (samples[-1]["slowdown"] if samples else None)}


def bg_stop(bg):
    if bg.get("dry"):
        return None
    t0 = time.time()
    if bg.get("spec"):
        r = subprocess.run(["bash", BG_CTL, "stop"], capture_output=True, text=True, timeout=600)
        log(f"BG stop ({BG_CTL}) rc {r.returncode} after {round(time.time() - t0)} s: {(r.stdout + r.stderr)[-200:].strip()}")
        try:
            return json.load(open(bg["spec"]))
        except Exception as e:
            log("bg_spec unreadable:", repr(e)[:100]); return None
    hook = os.environ.get("SYMBIOSYS_S2_BG_STOP")
    open(bg["stop"], "w").write(str(time.time()))
    if hook:
        subprocess.run(shlex.split(hook.format(stop=bg["stop"], pid=bg["pid"])), timeout=300)
    while bg.get("pid") and time.time() - t0 < 180:
        try:
            os.kill(bg["pid"], 0); time.sleep(3)
        except OSError:
            break
    log(f"BG stop {bg['pool']} after {round(time.time() - t0)} s"); return None


class Monitor:
    """1 Hz-ish /status samples during a round -> mean/max slowdown per pool, elastic awake samples (validity check)"""
    def __init__(self): self.samples = []; self.stop = False
    def run(self):
        while not self.stop:
            try:
                s = PT.snapshot_cached(cache_s=0.5); self.samples.append({"t": time.time(), "slowdown": s.get("slowdown"), "el": s.get("elastic_awake"), "in": s.get("in_flight")})
            except Exception:
                pass
            time.sleep(5)
    def summary(self, pool):
        xs = [x["slowdown"].get(pool) for x in self.samples if x.get("slowdown") and x["slowdown"].get(pool) is not None]
        el = sum(1 for x in self.samples if (x.get("el") or {}).get(pool))
        return {"n": len(self.samples), "mean": round(sum(xs) / len(xs), 2) if xs else None, "max": round(max(xs), 2) if xs else None, "min": round(min(xs), 2) if xs else None,
                "elastic_awake_samples": el, "all_pools_mean": {p: round(sum(v) / len(v), 2) for p in PT.POOLS for v in [[x["slowdown"].get(p) for x in self.samples if x.get("slowdown") and x["slowdown"].get(p) is not None]] if v}}


def run_all(d, s2_state_path, policy, cond, bg, extra_env=None):
    """all six benches x 20 items under the held condition at total concurrency CONC; -> {bench: {"summary","records"}}.
    extra_env(bench) -> dict adds control-specific variables (C2 guide off, C3 placebo table, C4 oracle step tiers)."""
    os.makedirs(d, exist_ok=True); jobs = []
    for b in C.BENCHES:
        os.makedirs(f"{d}/{b}", exist_ok=True)
        env = dict(os.environ, THINK_BUDGET="0", SYMBIOSYS_PER_STEP_TIERS="1", SYMBIOSYS_STATE=f"{STAGE1_STATES}/{b}/stage1.json", SYMBIOSYS_S2_POLICY=policy, AFLOW_SCENARIO_PROMPT="")
        if s2_state_path: env["SYMBIOSYS_S2_STATE"] = s2_state_path
        if DRY: env["SYMBIOSYS_S2_DRY"] = "1"; env["SYMBIOSYS_S2_SYNTH_COND"] = cond
        if extra_env: env.update(extra_env(b) or {})
        for iid in C.items(b):
            jobs.append((b, iid, env))
    random.Random(hash(d) & 0xffff).shuffle(jobs)
    script = f"{S2DIR}/run_candidate.sh"
    def one(j):
        b, iid, env = j; out = f"{d}/{b}/{iid.replace('/', '_')}.json"
        if DRY:
            return b, dry_case(b, iid, env, out, cond, policy)
        return b, C.run_case(b, script, iid, out, env, LOG)
    t0 = time.time()
    with ThreadPoolExecutor(CONC) as ex:
        res = list(ex.map(one, jobs))
    out = {}
    for b in C.BENCHES:
        recs = [r for bb, r in res if bb == b]; s = C.summ(recs); s["round_wall_s"] = round(time.time() - t0, 1); s["condition"] = cond; s["policy"] = policy
        out[b] = {"summary": s, "records": recs}; json.dump(out[b], open(f"{d}/{b}/round.json", "w"), indent=1)
        log(os.path.basename(d), b, policy, json.dumps({k: s[k] for k in ("pass", "score", "mean_wall", "p90_wall", "tier_calls", "errors")}))
    return out


def dry_case(b, iid, env, out, cond, policy):
    """no GPU: runs candidate_runner.py in DRY mode for the composer prompt/decision plumbing (real task loader, synthetic table), then a synthetic outcome"""
    rnd = random.Random(f"{b}{iid}{cond}{policy}")
    if policy == "on" and not os.path.exists(out):
        subprocess.run([f"{WORK}/venvs/aflow/bin/python", f"{S2DIR}/candidate_runner.py", b, iid, out], env=env, timeout=600, stdout=open(out + ".dry.log", "w"), stderr=subprocess.STDOUT)
    d = json.load(open(out)) if os.path.exists(out) else {"meta": {"traj": {}}}
    tr = (d.get("meta") or {}).get("traj") or {}; s2 = tr.get("s2") or {}; dec = (s2.get("decisions") or {}); tiers = dec.get("tiers") or {}
    pool = COND[cond][0]; steps = []
    for st, tier in (tiers.items() if tiers else [("answer", "L")]):
        slow = {"S": 1.05, "M": 1.05, "L": 1.05}; slow[pool] = COND[cond][2]
        lat = rnd.uniform(2, 12) * slow[tier]; steps.append({"step": st, "tier": tier, "served": tier, "in": rnd.randint(500, 4000), "out": rnd.randint(50, 900), "lat_s": round(lat, 2), "finish": "stop"})
    p = 1.0 if rnd.random() < (0.72 if policy == "off" else 0.70) else 0.0
    dec.setdefault("cf_plan", None); dec.setdefault("repeat_plan", None)
    return {"item": iid, "pass": int(p), "score": p, "status": "completed", "calls": len(steps), "in": sum(s["in"] for s in steps), "out": sum(s["out"] for s in steps),
            "wall": round(sum(s["lat_s"] for s in steps), 2), "tiers": {t: sum(1 for s in steps if s["tier"] == t) for t in C.TIERS}, "steps": steps,
            "dispatch": [{"step": s["step"], "tier": s["tier"], "slowdown_at_dispatch": {"S": 1.05, "M": 1.05, "L": 1.05, pool: COND[cond][2]}} for s in steps],
            "decisions": dec, "params": tr.get("plan") or {}, "policy": policy, "slowdown_at_start": (s2.get("snapshot") or {}).get("slowdown"), "band_at_start": (s2.get("snapshot") or {}).get("band")}


CONTROLS_EVERY_ROUND = os.environ.get("SYMBIOSYS_S2_CONTROLS", "C3").split(",")
ORACLE_FILE = os.environ.get("SYMBIOSYS_S2_ORACLE", f"{S2DIR}/oracle_hints.json")


def oracle_env(cond):
    if not os.path.exists(ORACLE_FILE): return None
    o = json.load(open(ORACLE_FILE)).get(cond)
    if not o: return None
    return lambda b: {"SYMBIOSYS_STEP_TIERS": ",".join(f"{s}:{t}" for s, t in (o.get(b) or {}).items())}


def round_under(cond, d, s2_state_path, policy, controls=False):
    """one BG hold: the main run (policy on/off) and, when controls=True, C2 (guide off) and C3 (placebo idle table) on the same items under the
    same load; the monitor covers the whole hold. -> (data, meta); controls' data in meta['controls_data'] (not serialised) / summaries in meta."""
    os.makedirs(d, exist_ok=True)
    PHASE[0] = f"hold {cond} {os.path.basename(d)}"; bg = bg_start(cond, d); ready = bg_wait_ready(bg); mon = Monitor()
    import threading; th = threading.Thread(target=mon.run, daemon=True)
    if not DRY: th.start()
    ctrl = {}
    try:
        data = run_all(d, s2_state_path, policy, cond, bg)
        if controls and policy == "on":
            if "C2" in CONTROLS_EVERY_ROUND:
                ctrl["C2_numbers_only"] = run_all(f"{d}/C2_numbers_only", s2_state_path, "on", cond, bg, lambda b: {"SYMBIOSYS_S2_GUIDE_OFF": "1"})
            if "C3" in CONTROLS_EVERY_ROUND:
                ctrl["C3_placebo"] = run_all(f"{d}/C3_placebo", s2_state_path, "on", cond, bg, lambda b: {"SYMBIOSYS_S2_COMPOSER_TABLE": "idle"})
    finally:
        mon.stop = True; spec = bg_stop(bg)
    ms = mon.summary(bg["pool"]) if not DRY else {"mean": bg["target"], "max": bg["target"], "elastic_awake_samples": 0, "n": 0}
    if spec:
        ms["controller"] = {"busy_verdict": spec.get("busy_verdict"), "ended_early": spec.get("ended_early"), "samples_window": (spec.get("samples_window") or {}).get(bg["pool"]), "spec": bg.get("spec"),
                            "elastic_before_hold": spec.get("elastic_before_hold"), "elastic_slept": spec.get("slept"), "elastic_at_hold_start": spec.get("at_hold_start") or spec.get("elastic_at_hold_start"),
                            "loaded_pool_elastic_awake_samples": spec.get("loaded_pool_elastic_awake_samples"), "shape": spec.get("shape")}
    verdict = str((spec or {}).get("busy_verdict", "")) if spec else ""
    valid = DRY or (verdict.startswith("busy") and "relieved" not in verdict and not (spec or {}).get("ended_early") and ms.get("elastic_awake_samples", 0) == 0)
    meta = {"condition": cond, "bg_pool": bg["pool"], "bg_conc": bg["conc"], "bg_target": bg["target"], "bg_shape": bg.get("shape", bg["pool"]), "bg_ready": ready, "bg_measured": ms, "valid": valid, "policy": policy, "conc": CONC,
            "elastic_ok": ms.get("elastic_awake_samples", 0) == 0, "s2_state": s2_state_path, "s2_state_md5": ST.state_md5(s2_state_path) if s2_state_path else None, "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "controls": {k: {b: {kk: v[b]["summary"][kk] for kk in ("pass", "score", "mean_wall", "tier_calls")} for b in v} for k, v in ctrl.items()}}
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1); log(f"ROUND {os.path.basename(d)} {cond} {policy}: bg {ms} valid={valid} controls={list(ctrl)}")
    meta["controls_data"] = ctrl
    return data, meta


def guide_off(cond, tree):
    """C2 once per condition: table ON, guide/rules OFF, with the state the condition's FIRST learning round uses"""
    if cond != "L-heavy": return None
    d = f"{RUNS}/guide_off/{cond}/run1"
    if os.path.exists(f"{d}/meta.json"): return EX.load_round(d)
    unmeasured = [t for t in tree["states"] if not tree["states"][t]["measured"]]
    cur = unmeasured[-1] if unmeasured else "s0"; st_path = tree["states"][cur]["path"]
    log(f"CONTROL C2 guide-off {cond} with state {cur}")
    os.makedirs(d, exist_ok=True); bg = bg_start(cond, d); bg_wait_ready(bg)
    try:
        data = run_all(d, st_path, "on", cond, bg, lambda b: {"SYMBIOSYS_S2_GUIDE_OFF": "1"})
    finally:
        spec = bg_stop(bg)
    json.dump({"condition": cond, "policy": "on, guide off (C2)", "state": cur, "bg_spec": (bg or {}).get("spec"), "busy_verdict": (spec or {}).get("busy_verdict"), "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(f"{d}/meta.json", "w"), indent=1)
    return data


def oracle(cond):
    """C4 once per condition: Stage I workflows with FIXED per-step hints from the idle A/B tables (a fixed-hint reference, not an upper bound); skipped when
    the hint set for the condition is empty (then C4 == C1 byte-for-byte) or the condition is not L-heavy (§7.2 triage)"""
    if cond != "L-heavy": return None
    fn = oracle_env(cond)
    if fn is None or not any((json.load(open(ORACLE_FILE)).get(cond) or {}).values()): return None
    d = f"{RUNS}/oracle/{cond}/run1"
    if os.path.exists(f"{d}/meta.json"): return EX.load_round(d)
    log(f"CONTROL C4 fixed-hint reference {cond}")
    return run_all_under(cond, d, fn)


def run_all_under(cond, d, extra_env):
    os.makedirs(d, exist_ok=True); bg = bg_start(cond, d); bg_wait_ready(bg)
    try:
        data = run_all(d, None, "off", cond, bg, extra_env)
    finally:
        spec = bg_stop(bg)
    json.dump({"condition": cond, "policy": "off+fixed_step_tiers (C4)", "busy_verdict": (spec or {}).get("busy_verdict"), "bg_spec": bg.get("spec"), "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(f"{d}/meta.json", "w"), indent=1)
    return data


_TT = {}
def template_tiers(b):
    """the Stage I template's tiers under force_tiered = all L (step list from the menu)"""
    if b not in _TT:
        try:
            sys.path.insert(0, V2); import menu as M
            st = json.load(open(f"{STAGE1_STATES}/{b}/stage1.json")); T, _ = M.validate_template(b, st["template"], force_tiered=True)
            _TT[b] = ({s: M.step_tier(T, s) for s in M.tier_steps(b, T) if s != "composer"}, M.defaults(b, T))
        except Exception as e:
            log("template_tiers failed", b, repr(e)[:80]); _TT[b] = ({}, None)
    return _TT[b][0]


def template_defaults(b):
    template_tiers(b); return _TT[b][1]


def macro_jct(data):
    return round(sum(v["summary"]["mean_wall"] for v in data.values()) / len(data), 2)


def baseline(cond):
    d = f"{RUNS}/baseline/{cond}/run1"
    if os.path.exists(f"{d}/meta.json") and all(os.path.exists(f"{d}/{b}/round.json") for b in C.BENCHES):
        return EX.load_round(d), json.load(open(f"{d}/meta.json"))
    log(f"BASELINE {cond}: Stage I policy off under the condition")
    return round_under(cond, d, None, "off")


def feasible(data, base):
    bad = []
    for b in C.BENCHES:
        if b in data and b in base:
            ok, key, cv, bv = C.quality_ok(data[b]["summary"], base[b]["summary"], b)
            if not ok: bad.append(f"{b}:{key} {cv}<{bv}-{C.TOL_ITEMS}")
    return not bad, bad


def learn():
    os.makedirs(RUNS, exist_ok=True); tf = f"{RUNS}/tree.json"
    tree = json.load(open(tf)) if os.path.exists(tf) else {"order": [], "nodes": {}, "states": {}}
    seed = os.environ.get("SYMBIOSYS_S2_STATE0") or f"{RUNS}/s0.json"
    if not os.path.exists(seed):
        ST.seed_state(STAGE1_STATES, seed); log("seed state written", seed)
    if "s0" not in tree["states"]:
        tree["states"]["s0"] = {"path": seed, "parent": None, "measured": {}}
    def save(): json.dump(tree, open(tf, "w"), indent=1)
    heartbeat(); resume_pending_examiner(tree, save)
    def score(tag):
        """-> (L-heavy ratio or None, feasible on all valid conditions, #valid conditions, uptake gates ok). A state without a valid L-heavy
        measurement is NOT a candidate (ranking by condition, not by policy). Gates = U1 - U1_noise >= .20 and U0 >= .80 (L-heavy)."""
        m = tree["states"][tag]["measured"]; lh = m.get("L-heavy")
        if not lh or not lh.get("valid"): return None, False, 0, False
        valid = [v for v in m.values() if v.get("valid")]
        g = lh.get("gates") or {}
        return lh["jct_ratio"], all(v["feasible"] for v in valid), len(valid), bool(g.get("U1_excess_ok")) and bool(g.get("U0_ok"))
    def current():
        """selection = feasible first, then uptake gates, then L-heavy JCT ratio, then #conditions - never outcome alone"""
        best = None
        for tag in tree["states"]:
            sc, feas, n, gates = score(tag)
            if sc is None: continue
            key = (0 if feas else 1, 0 if gates else 1, sc, -n)
            if best is None or key < best[0]: best = (key, tag)
        return best[1] if best else "s0"
    per_cond = {c: sum(1 for t in tree["order"] if tree["nodes"][t]["condition"] == c and tree["nodes"][t].get("valid")) for c in ORDER}
    k = len(tree["order"])
    while k < MAX_ROUNDS and sum(per_cond.values()) < len(PLAN):
        dl = open(f"{RUNS}/DEADLINE").read().split()[0] if os.path.exists(f"{RUNS}/DEADLINE") else DEADLINE
        if dl and not DRY and time.strftime("%H:%M", time.gmtime()) >= dl:
            DEADLINE_HIT.append(dl)
            log(f"deadline {dl}Z reached before round {k + 1}: stop learning, verify"); break
        cond = PLAN[min(sum(per_cond.values()), len(PLAN) - 1)]; k += 1
        avail = lambda c: c in ORDER and per_cond[c] < PER_COND and not (c == "M-busy" and m_conc() is None and not DRY)
        if not avail(cond):
            alts = [c for c in ORDER if avail(c)]
            if not alts: log("no available condition left"); break
            if cond == "M-busy": log("M-busy skipped: SYMBIOSYS_S2_M_CONC not set")
            cond = alts[0]
        base, bmeta = baseline(cond); orc = oracle(cond); c2 = guide_off(cond, tree)
        unmeasured = [t for t in tree["states"] if not tree["states"][t]["measured"]]
        cur = unmeasured[-1] if unmeasured else current(); st_path = tree["states"][cur]["path"]; tag = f"r{k + 1}"; d = f"{RUNS}/{tag}"
        log(f"round {tag}: condition {cond} with state {cur} ({ST.state_md5(st_path)[:8]})")
        c3_done = any(os.path.exists(f"{RUNS}/{t}/C3_placebo/{C.BENCHES[0]}/round.json") for t in tree["order"] if tree["nodes"][t]["condition"] == cond)
        data, meta = round_under(cond, d, st_path, "on", controls=(cond == "L-heavy" or not c3_done))
        if not meta.get("controls_data", {}).get("C3_placebo") and c3_done:
            prev = [t for t in tree["order"] if tree["nodes"][t]["condition"] == cond and os.path.exists(f"{RUNS}/{t}/C3_placebo/{C.BENCHES[0]}/round.json")][-1]
            meta.setdefault("controls_data", {})["C3_placebo"] = EX.load_round(f"{RUNS}/{prev}/C3_placebo"); meta["c3_reused_from"] = prev
        ctrl = meta.pop("controls_data", {}); ctrl["C1_table_off"] = base
        if orc: ctrl["C4_oracle"] = orc
        if c2 and "C2_numbers_only" not in ctrl: ctrl["C2_numbers_only"] = c2
        import uptake as U
        up = U.compute(data, ctrl.get("C3_placebo"), {b: template_tiers(b) for b in C.BENCHES}, {b: template_defaults(b) for b in C.BENCHES}, base); ug = U.gates(up)
        json.dump({"uptake": up, "gates": ug}, open(f"{d}/uptake.json", "w"), indent=1)
        feas, bad = feasible(data, base); mj = macro_jct(data); bj = macro_jct(base)
        tree["nodes"][tag] = {"condition": cond, "state": cur, "feasible": feas, "infeasible": bad, "macro_jct": mj, "baseline_macro_jct": bj, "jct_ratio": round(mj / max(bj, 0.01), 3), "valid": meta["valid"], "bg": meta["bg_measured"],
                              "uptake": {k: up.get(k) for k in ("U1", "U1_noise", "U1_excess", "U0", "U2", "U3", "U3_kept_with_reason", "U4")}, "gates": ug, "non_harm_test": cond != "L-heavy",
                              "controls": meta.get("controls"), "controls_macro_jct": {k: macro_jct(v) for k, v in ctrl.items() if v}}
        tree["order"].append(tag)
        if not meta["valid"]:
            tree.setdefault("invalid_rounds", []).append({"round": tag, "condition": cond, "verdict": (meta["bg_measured"].get("controller") or {}).get("busy_verdict"), "state": cur})
            tree["states"][cur]["measured"].setdefault("_invalid", []).append({"round": tag, "condition": cond}); save()
            log(f"round {tag} INVALID for {cond} ({(meta['bg_measured'].get('controller') or {}).get('busy_verdict')}): no examiner, condition will be re-run; waiting for runs/GO_BG before the next hold"); continue
        per_cond[cond] += 1
        tree["states"][cur]["measured"][cond] = {"round": tag, "feasible": feas, "jct_ratio": tree["nodes"][tag]["jct_ratio"], "valid": meta["valid"], "gates": ug, "U1_excess": up.get("U1_excess"), "U0": up.get("U0")}
        save(); log(f"after {tag}: state {cur} feasible={feas} {bad} macro JCT {mj} vs baseline {bj} ratio {tree['nodes'][tag]['jct_ratio']} valid={meta['valid']} uptake U1 {up.get('U1')} noise {up.get('U1_noise')} excess {up.get('U1_excess')} U0 {up.get('U0')} U3 {up.get('U3')} U4 {up.get('U4')} gates {ug}")
        run_examiner(tree, tag, cond, cur, data, base, ctrl, up, meta, save)
    freeze(tree); save()


def tier_ab_file(app, ext):
    """idle per-step tier A/B table of an application (scripts/measure_stage1.sh); falls back to the shipped experience/<app>/tier_ab.*"""
    f = f"{TIER_AB_DIR}/{app}/tier_ab.{ext}"
    return f if os.path.exists(f) else f"{ROOT}/experience/{app}/tier_ab.{ext}"


def run_examiner(tree, tag, cond, cur, data, base, ctrl, up, meta, save):
    """examiner -> new state s<n> (a failed/unsafe examiner output leaves the state unchanged; the round still counts)"""
    st_path = tree["states"][cur]["path"]; state = json.load(open(st_path))
    abp = [tier_ab_file(b, "md") for b in C.BENCHES]
    PHASE[0] = f"examiner {tag}"
    try:
        edits, counts, hits = EX.examine(state, data, base, {**meta, "bg_measured": (meta.get("bg_measured") or {}).get("mean"), "ab_paths": abp}, RUNS, tag, dry=DRY, controls=ctrl, uptake_obj=up)
    except Exception as e:
        log(f"examiner {tag} FAILED ({repr(e)[:160]}): state unchanged"); tree["nodes"][tag]["examiner"] = {"applied": False, "error": repr(e)[:200]}; save(); return
    finally:
        PHASE[0] = "learning"
    if edits is None or hits:
        log(f"examiner {tag}: no state change (edits={'none' if edits is None else 'present'}, leakage hits={hits})"); tree["nodes"][tag]["examiner"] = {"applied": False, "hits": hits, "counts": counts}; save(); return
    n = 1 + max([int(t[1:]) for t in tree["states"] if t[1:].isdigit()] or [0]); ntag = f"s{n}"
    new, changed = ST.apply_edits(state, edits, ntag, evidence={"round": tag, **counts})
    np_ = f"{RUNS}/{ntag}.json"; json.dump(new, open(np_, "w"), indent=1)
    tree["states"][ntag] = {"path": np_, "parent": cur, "measured": {}, "changed": changed, "from_round": tag}
    tree["nodes"][tag]["examiner"] = {"applied": True, "new_state": ntag, "changed": changed, "counts": counts, "summary": edits.get("change_summary", "")[:300], "diagnosis": str(edits.get("diagnosis", ""))[:600]}; save()
    log(f"examiner {tag}: -> {ntag} changed {changed}; DIAGNOSIS: {str(edits.get('diagnosis', ''))[:300]}; {edits.get('change_summary', '')[:200]}")


def resume_pending_examiner(tree, save):
    """RESUME: a valid round that completed but whose examiner never ran (crash) is examined from its on-disk data; nothing is re-executed"""
    for tag in tree["order"]:
        n = tree["nodes"][tag]
        if not n.get("valid") or n.get("examiner") is not None: continue
        d = f"{RUNS}/{tag}"; cond = n["condition"]; cur = n["state"]
        if not all(os.path.exists(f"{d}/{b}/round.json") for b in C.BENCHES): continue
        log(f"RESUME: examiner for completed round {tag} ({cond}, state {cur}) from disk")
        data = EX.load_round(d); base, _ = baseline(cond); meta = json.load(open(f"{d}/meta.json")) if os.path.exists(f"{d}/meta.json") else {"condition": cond, "bg_pool": COND[cond][0], "bg_target": COND[cond][2], "bg_measured": {}, "conc": CONC, "elastic_ok": None}
        ctrl = {"C1_table_off": base}
        if os.path.exists(f"{d}/C3_placebo/{C.BENCHES[0]}/round.json"): ctrl["C3_placebo"] = EX.load_round(f"{d}/C3_placebo")
        for name, dd in (("C2_numbers_only", f"{RUNS}/guide_off/{cond}/run1"), ("C4_oracle", f"{RUNS}/oracle/{cond}/run1")):
            if os.path.exists(f"{dd}/meta.json"): ctrl[name] = EX.load_round(dd)
        import uptake as U
        up = U.compute(data, ctrl.get("C3_placebo"), {b: template_tiers(b) for b in C.BENCHES}, {b: template_defaults(b) for b in C.BENCHES}, base)
        json.dump({"uptake": up, "gates": U.gates(up), "recomputed": "resume: flow-step counting + U0 vs C1 plan"}, open(f"{d}/uptake.json", "w"), indent=1)
        n["uptake"] = {k: up.get(k) for k in ("U1", "U1_noise", "U1_excess", "U0", "U0_defaults", "U2", "U3", "U3_kept_with_reason", "U4")}; n["gates"] = U.gates(up)
        tree["states"][cur]["measured"][cond].update({"gates": n["gates"], "U1_excess": up.get("U1_excess"), "U0": up.get("U0")}); save()
        run_examiner(tree, tag, cond, cur, data, base, ctrl, up, meta, save)


PHASE = ["starting"]


def heartbeat():
    import threading
    def beat():
        while True:
            try:
                open(f"{RUNS}/HEARTBEAT", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + f" pid {os.getpid()} phase {PHASE[0]}\n")
            except Exception:
                pass
            time.sleep(60)
    threading.Thread(target=beat, daemon=True).start()


def freeze(tree):
    """candidates = states with a VALID L-heavy measurement, ranked (feasible on all valid conditions, uptake gates, L-heavy JCT ratio, #conditions);
    §7.2 triage: TOP-1 verify = 2 extra L-heavy runs (3-run means) + 1 extra run on each other condition it was measured in (non-harm: quality kept,
    JCT not worse than policy-off); a failed candidate -> next (max 3). frozen/ gets s2_state.json + S2_FROZEN.json + idle_refs.json (pinned)."""
    ranked = []
    for tag, s in tree["states"].items():
        lh = s["measured"].get("L-heavy")
        if not lh or not lh.get("valid"): continue
        valid = {c: v for c, v in s["measured"].items() if v.get("valid")}; g = lh.get("gates") or {}
        gates = bool(g.get("U1_excess_ok")) and bool(g.get("U0_ok"))
        ranked.append(((0 if all(v["feasible"] for v in valid.values()) else 1, 0 if gates else 1, lh["jct_ratio"], -len(valid)), tag))
    ranked.sort(); cands = [t for _, t in ranked[:3]]; log("freeze candidates (ranked; L-heavy ratio first):", [(t, k) for k, t in ranked[:3]])
    nver = int(os.environ.get("SYMBIOSYS_S2_VERIFY_RUNS", "2"))
    result = {"rule": "best state by (feasible on all valid conditions, uptake gates U1-noise >= .20 & U0 >= .80, L-heavy JCT ratio vs the all-L baseline, #conditions); top-1 verified: 2 extra L-heavy runs (3-run means) + 1 run per other measured condition (non-harm); next candidate on failure (max 3)", "candidates": {}}
    for tag in cands:
        path = tree["states"][tag]["path"]; ok_all = True; per = {}
        for cond in [c for c in ORDER if c in tree["states"][tag]["measured"] and tree["states"][tag]["measured"][c].get("valid")]:
            base, _ = baseline(cond); runs = [EX.load_round(f"{RUNS}/{tree['states'][tag]['measured'][cond]['round']}")]
            bases = [base]
            if cond == "L-heavy":
                d2 = f"{RUNS}/baseline/{cond}/run2"
                if os.path.exists(f"{d2}/meta.json"): bases.append(EX.load_round(d2))
                else:
                    log(f"verify: extra C1 baseline run for {cond}"); bases.append(round_under(cond, d2, None, "off")[0])
            extra = nver if cond == "L-heavy" else 1
            os.environ["SYMBIOSYS_S2_CF"] = "0"; os.environ["SYMBIOSYS_S2_CF_REPEAT"] = "0"
            for k in range(extra):
                d = f"{RUNS}/verify/{tag}/{cond}/run{k + 2}"
                data, meta = (EX.load_round(d), json.load(open(f"{d}/meta.json"))) if os.path.exists(f"{d}/meta.json") else round_under(cond, d, path, "on")
                runs.append(data)
            feas_b = {}
            for b in C.BENCHES:
                key = "pass" if C.BINARY[b] else "score"
                mean_c = sum(r[b]["summary"][key] for r in runs) / len(runs); bv = sum(x[b]["summary"][key] for x in bases) / len(bases)
                feas_b[b] = {"mean": round(mean_c, 3), "base": round(bv, 3), "base_runs": len(bases), "ok": mean_c >= bv - C.TOL_ITEMS}
            bj = sum(macro_jct(x) for x in bases) / len(bases)
            jct = sum(macro_jct(r) for r in runs) / len(runs)
            per[cond] = {"runs": len(runs), "feasible": all(v["ok"] for v in feas_b.values()), "per_bench": feas_b, "macro_jct": round(jct, 2), "baseline": round(bj, 2), "ratio": round(jct / max(bj, 0.01), 3),
                         "non_harm_ok": (cond == "L-heavy") or (jct <= bj * 1.05)}
            ok_all &= per[cond]["feasible"] and per[cond]["non_harm_ok"]; log(f"verify {tag} {cond}: {json.dumps(per[cond])}")
        result["candidates"][tag] = {"per_condition": per, "feasible_all": ok_all}
        if ok_all:
            result["frozen"] = tag; result["state"] = path; break
    label = "VERIFIED"
    if "frozen" not in result:
        result["frozen"] = None; result["fallback"] = "no candidate verified feasible on every measured condition -> EXPLORATORY deployment of the top-1 candidate (not verified), labelled"
        if cands:
            top = cands[0]; failed = [f"{cond}:{','.join(b for b, v in c['per_bench'].items() if not v['ok'])}" for cond, c in result["candidates"].get(top, {}).get("per_condition", {}).items() if not c["feasible"]]
            result["exploratory"] = top; result["state"] = tree["states"][top]["path"]; label = f"EXPLORATORY — not verified (failed the -1 screen on {'; '.join(failed) or 'n/a'})"
    if result.get("state"):
        import shutil, hashlib
        fd = f"{os.path.dirname(RUNS)}/frozen"; os.makedirs(fd, exist_ok=True); shutil.copy(result["state"], f"{fd}/s2_state.json")
        if os.path.exists(PT.IDLE_REFS_FILE): shutil.copy(PT.IDLE_REFS_FILE, f"{fd}/idle_refs.json")
        json.dump({"frozen": result.get("frozen"), "exploratory": result.get("exploratory"), "label": label, "state_md5": hashlib.md5(open(f"{fd}/s2_state.json", "rb").read()).hexdigest(), "idle_refs_md5": hashlib.md5(open(f"{fd}/idle_refs.json", "rb").read()).hexdigest() if os.path.exists(f"{fd}/idle_refs.json") else None,
                   "runs": RUNS, "rule": result["rule"], "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(f"{fd}/S2_FROZEN.json", "w"), indent=1)
    result["label"] = label
    json.dump(result, open(f"{RUNS}/frozen.json", "w"), indent=1); log("FROZEN", json.dumps({k: v for k, v in result.items() if k != "candidates"}))
    return result


if __name__ == "__main__":
    cmd = sys.argv[1]
    os.makedirs(RUNS, exist_ok=True)
    if cmd == "learn":
        try:
            learn()
        except BaseException as e:
            import traceback; tb = traceback.format_exc()
            open(f"{RUNS}/CRASHED", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n" + tb)
            log("CRASHED:", tb.strip().splitlines()[-1][:200]); raise
    elif cmd == "dry":
        os.environ["SYMBIOSYS_S2_DRY"] = "1"; DRY = True; MAX_ROUNDS = int(os.environ.get("SYMBIOSYS_S2_MAX_ROUNDS", "2")); learn()
    elif cmd == "baseline":
        baseline(sys.argv[2])
    elif cmd == "round":
        round_under(sys.argv[2], sys.argv[4], sys.argv[3], "on")
    elif cmd == "verify":
        tree = json.load(open(f"{RUNS}/tree.json")); freeze(tree)
