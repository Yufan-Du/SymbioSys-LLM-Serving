#!/usr/bin/env python3
# Score one replay run (one mixed serving test over the 6 applications):  python score_run.py <outdir>
#   * cut requests (not finished within the per-request limit PER_REQ_CUTOFF_S = 900 s, from _replay.json) score q = 0 and
#     JCT = per_request_cutoff_s; without a per-request cutoff in _replay.json: JCT = global cutoff - arrival. Error / empty outputs score 0.
#   * per-application quality (primary metric first):
#       bcp            accuracy, official BrowseComp-Plus judge via bench/bcp/verdict_cache
#       hotpotqa       mean F1
#       humaneval_pro  pass@1          bcb  pass@1
#       tp             FINAL pass rate: parser (Qwen3-32B 'judge' :8105) + official checker + official aggregation (tp_score.py, TravelPlanner
#                      venv); also delivery, commonsense / hard MICRO and MACRO pass rates
#       foqa           official LOOSE accuracy (main) + strict (foqa_score.py, FanOutQA venv)
#     macro quality = unweighted mean of the 6 primary metrics
#   * latency: nearest-rank percentiles (flagged '*' when a cut request's lower bound is <= the value), mean JCT, "done <= k min" curve;
#     per-application table, cut rate / JCT / quality by arrival-time bin, model split (output files; gateway requests.jsonl in the replay
#     window), GPU-s (base pools in use x wall + elastic replica awake time; all 4 base GPUs x wall + elastic).
#   Writes <outdir>/_scored.json (per request) and prints the tables.
# env: CURVE_MIN (default 1,2,3,5,7,10), ARR_BIN_S (default 60), SCORE_NO_TP=1 (skip the TP parser, e.g. when :8105 is down -> TP = n/a),
#      GATEWAY_LOG_DIR (default $SYMBIOSYS_WORK/logs/gateway)
import json, os, sys, glob, statistics as st, importlib.util, collections, math, subprocess, hashlib
O = sys.argv[1]; R0 = json.load(open(f"{O}/_replay.json")); CUT = float(R0.get("global_cutoff_s") or 600.0); DL = CUT
PRC = float(R0.get("per_request_cutoff_s") or 0)   # per-request cutoff; 0 = global-cutoff rule
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(HERE))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
H = os.path.join(ROOT, "bench")
GWLOG = os.environ.get("GATEWAY_LOG_DIR") or os.path.join(WORK, "logs", "gateway")
EV = {"humaneval_pro": "codepro", "hotpotqa": "hotpotqa", "bcb": "bcb", "bcp": "bcp"}
def evaluator(b):
    p = f"{H}/{EV[b]}/eval_case.py"; spec = importlib.util.spec_from_file_location(f"ev_{EV[b]}", p); m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(p)); spec.loader.exec_module(m); return m.eval_case
sys.path.insert(0, f"{H}/bcp"); import verdict_cache as VC
R = json.load(open(f"{O}/_replay.json")); rows = R["rows"]
BENCHES = ["bcp", "hotpotqa", "humaneval_pro", "bcb", "tp", "foqa"]
present = {r["bench"] for r in rows}
assert present <= set(BENCHES), f"unknown bench in replay: {present - set(BENCHES)}"
B = [b for b in BENCHES if b in present]
EVS = {b: evaluator(b) for b in EV if b in present}
def pct(v, q):  # nearest-rank on sorted list
    v = sorted(v); return v[min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))]
METRIC = {"bcp": "acc (official judge)", "hotpotqa": "mean F1", "humaneval_pro": "pass@1", "bcb": "pass@1", "tp": "final pass (official)", "foqa": "loose acc (official)"}
recs = []; newq = {"tp": [], "foqa": []}
for r in rows:
    f = f"{O}/{r['idx']:03d}_{r['bench']}_{r['case_id'].replace('/', '__')}.json"
    try: d = json.load(open(f))
    except Exception: d = {}
    m = d.get("meta") or {}; status = str(d.get("status") or "no_output")
    timed_out = bool(r.get("cut")) or bool(m.get("deadline_hit")) or (not r["finished"]) or "deadline" in status
    if timed_out: cls = "timed_out"   # = cut at the per-request cutoff (or the global backstop / a deadline stub)
    elif status == "completed": cls = "completed"
    else: cls = "error"
    q = 0.0; q2 = None
    txt = d.get("answer_text") or ""
    b = r["bench"]
    if cls == "completed" and txt.strip():
        if b == "bcp": e = VC.cached_eval(f, r["case_id"], txt)
        elif b in EVS: e = EVS[b](b, r["case_id"], txt)
        else: e = None
        if e is not None: q = float(e.get("f1", e.get("score", 0)) or 0) if b == "hotpotqa" else float(bool(e.get("pass")))
    if b in newq:   # scored below in the bench's own venv; cut / error / empty -> undelivered (text "")
        newq[b].append({"key": r["idx"], "case": r["case_id"], "text": txt if (cls == "completed" and txt.strip()) else ""})
    jct = (round(min(PRC, CUT - r["t_arrival"]), 2) if PRC > 0 else round(CUT - r["t_arrival"], 2)) if timed_out else r["jct"]   # cut -> JCT = per-request cutoff
    calls = d.get("calls") or []
    recs.append(dict(idx=r["idx"], bench=b, case=r["case_id"], cls=cls, status=status, q=q, q2=q2, jct=jct, raw_jct=r["jct"], t_arrival=r["t_arrival"],
                     ncalls=len(calls), tin=sum(c.get("in") or 0 for c in calls), tout=sum(c.get("out") or 0 for c in calls),
                     models=collections.Counter(c.get("served_model") or c.get("model") for c in calls),
                     roles=collections.Counter(("ctrl" if c.get("role") in ("SOPGenerator", "Watcher", "Analysis") else "worker" if str(c.get("role", "")).startswith("worker:") else str(c.get("role"))) for c in calls),
                     pf=m.get("par_fanout"), shim=m.get("shim_md5"), stale=m.get("shim_stale"), scn=m.get("scenario_md5"),
                     route_system=(m.get("route") or {}).get("system"), backend=m.get("backend"), tb=m.get("think_budget")))
byidx = {x["idx"]: x for x in recs}
extra = {}
def venv_run(py, script, X, outn, *more):
    inp = f"{O}/_{outn}_in.json"; outp = f"{O}/_{outn}.json"; json.dump(X, open(inp, "w"))
    p = subprocess.run([py, f"{HERE}/{script}", inp, outp, *more], capture_output=True, text=True)
    if p.returncode != 0: raise SystemExit(f"{script} failed rc {p.returncode}: {p.stderr[-2000:]}")
    return json.load(open(outp))
if newq["tp"]:
    if os.environ.get("SCORE_NO_TP") == "1":
        extra["tp"] = None; print("TP scoring SKIPPED (SCORE_NO_TP=1)")
    else:
        T = venv_run(os.environ.get("TP_PYTHON") or f"{WORK}/venvs/travelplanner/bin/python", "tp_score.py", newq["tp"], "tp_scores", f"{O}/_tp_parse_cache.json")
        for it in T["per_item"]:
            x = byidx[it["key"]]; x["q"] = float(it["final"]); x["tp"] = it
        extra["tp"] = T
if newq["foqa"]:
    F = venv_run(os.environ.get("FOQA_PYTHON") or f"{WORK}/venvs/fanoutqa/bin/python", "foqa_score.py", newq["foqa"], "foqa_scores")
    for it in F["per_item"]:
        x = byidx[it["key"]]; x["q"] = float(it["loose"]); x["q2"] = float(it["strict"])
    extra["foqa"] = F
json.dump(recs, open(f"{O}/_scored.json", "w"), indent=1, default=dict)
CURVE = tuple(int(x) for x in os.environ.get("CURVE_MIN", "1,2,3,5,7,10").split(","))
def grp(b): return [x for x in recs if b == "ALL" or x["bench"] == b]
def qmean(b): return st.mean([x["q"] for x in grp(b)]) if grp(b) else float("nan")
print(f"run {O}\nsystem {R0.get('system')} | arrivals sha1 {R0.get('sha1')} | lambda {R0.get('lambda')} | cutoff {CUT:.0f} s (global backstop) | per-request cutoff {PRC:.0f} s | env SYS_BACKEND={R0.get('env_SYS_BACKEND')} PAR_FANOUT={R0.get('env_PAR_FANOUT')} | replay wall {R0.get('wall_total')} s")
print(f"n={len(recs)} completed={sum(x['cls']=='completed' for x in recs)} cut_at_cutoff={sum(x['cls']=='timed_out' for x in recs)} errors={sum(x['cls']=='error' for x in recs)}")
print("error statuses:", dict(collections.Counter(x["status"] for x in recs if x["cls"] == "error")))
print("par_fanout:", dict(collections.Counter(x["pf"] for x in recs)), "shim:", dict(collections.Counter((x["shim"] or "")[:8] for x in recs)), "stale:", dict(collections.Counter(x["stale"] for x in recs)),
      "scn:", dict(collections.Counter((x["scn"] or "")[:8] for x in recs)), "backend:", dict(collections.Counter(x["backend"] for x in recs)), "think_budget:", dict(collections.Counter(x["tb"] for x in recs)))
print("route systems:", dict(collections.Counter(f"{x['bench']}->{x['route_system']}" for x in recs)))
# ---------------- quality
print("\nQUALITY (cut / error / empty = 0)\n| bench | n | completed | cut | errors | quality | metric | secondary |\n|---|---|---|---|---|---|---|---|")
for b in B + ["ALL"]:
    g = grp(b)
    if b == "ALL":
        qv = st.mean([qmean(bb) for bb in B]); met = f"macro-avg of {len(B)} benches"; sec = ""
    else:
        qv = qmean(b); met = METRIC[b]; sec = ""
        if b in ("bcp", "humaneval_pro", "bcb"): sec = f"{int(sum(x['q'] for x in g))}/{len(g)}"
        if b == "tp":
            a = (extra.get("tp") or {}).get("aggregate")
            if a: sec = (f"{int(round(a['Final Pass Rate'] * a['N']))}/{a['N']}; delivery {a['Delivery Rate']:.3f}; CS micro {a['Commonsense Constraint Micro Pass Rate']:.3f}, "
                         f"CS macro {a['Commonsense Constraint Macro Pass Rate']:.3f}; hard micro {a['Hard Constraint Micro Pass Rate']:.3f}, hard macro {a['Hard Constraint Macro Pass Rate']:.3f}; "
                         f"parse fails on non-empty {extra['tp']['parse_fail_on_nonempty']}")
            elif extra.get("tp", 0) is None: sec = "NOT SCORED"; qv = float("nan")
        if b == "foqa": sec = f"strict {st.mean([x['q2'] or 0 for x in g]):.3f} ({int(sum(x['q2'] or 0 for x in g))}/{len(g)})"
    print(f"| {b} | {len(g)} | {sum(x['cls']=='completed' for x in g)} | {sum(x['cls']=='timed_out' for x in g)} | {sum(x['cls']=='error' for x in g)} | {qv:.3f} | {met} | {sec} |")
# ---------------- latency
print(f"\nLATENCY (JCT s; cut at {PRC:.0f} s after its own arrival -> JCT = {PRC:.0f}; global backstop {CUT:.0f} s; '*' = a cut request's lower bound is <= this percentile (approximate))\n| bench | n | P50 | P90 | P95 | restricted-mean JCT | cut rate | done ≤" + "/".join(map(str, CURVE)) + " min | calls (median / total) | tokens in/out total | models |\n|---|---|---|---|---|---|---|---|---|---|---|")
mj = {}
for b in B + ["ALL"]:
    g = grp(b); j = [x["jct"] for x in g]
    cuts = [x["jct"] for x in g if x["cls"] == "timed_out"]
    def P(q):
        v = pct(j, q); return f"{v:.0f}*" if any(c <= v for c in cuts) else f"{v:.0f}"
    curve = "/".join(f"{sum(1 for x in g if x['cls']=='completed' and x['jct'] <= t*60)/len(g):.2f}" for t in CURVE)
    mods = collections.Counter(); [mods.update(x["models"]) for x in g]
    mj[b] = st.mean(j)
    print(f"| {b} | {len(g)} | {P(.5)} | {P(.9)} | {P(.95)} | {st.mean(j):.0f} | {sum(x['cls']=='timed_out' for x in g)/len(g):.2f} | {curve} | {st.median([x['ncalls'] for x in g]):.0f} / {sum(x['ncalls'] for x in g)} | {sum(x['tin'] for x in g)/1e6:.2f}M / {sum(x['tout'] for x in g)/1e6:.2f}M | {dict(mods)} |")
print(f"macro mean JCT (mean of the {len(B)} per-bench restricted means): {st.mean([mj[b] for b in B]):.1f} s")
# ---------------- per-bench summary table (one row per bench, the table the paper uses)
print("\nPER-BENCH SUMMARY\n| bench | quality | metric | mean JCT (s) | P50 / P90 (s) | cut rate | calls/req | S / M / L calls |\n|---|---|---|---|---|---|---|---|")
def sml(g):
    c = collections.Counter(); [c.update(x["models"]) for x in g]
    tot = sum(c.values()) or 1
    return " / ".join(f"{c.get(k, 0)} ({c.get(k, 0)/tot:.0%})" for k in ("S", "M", "L")) + ("" if set(c) <= {"S", "M", "L"} else f" other {dict((k, v) for k, v in c.items() if k not in ('S', 'M', 'L'))}")
for b in B:
    g = grp(b); j = [x["jct"] for x in g]
    print(f"| {b} | {qmean(b):.3f} | {METRIC[b]} | {st.mean(j):.1f} | {pct(j, .5):.0f} / {pct(j, .9):.0f} | {sum(x['cls']=='timed_out' for x in g)/len(g):.2f} | {st.mean([x['ncalls'] for x in g]):.1f} | {sml(g)} |")
g = grp("ALL"); print(f"| **macro / all** | **{st.mean([qmean(bb) for bb in B]):.3f}** | macro of {len(B)} | **{st.mean([mj[b] for b in B]):.1f}** (macro) | {pct([x['jct'] for x in g], .5):.0f} / {pct([x['jct'] for x in g], .9):.0f} | {sum(x['cls']=='timed_out' for x in g)/len(g):.2f} | {st.mean([x['ncalls'] for x in g]):.1f} | {sml(g)} |")
# ---------------- by arrival time
BIN = float(os.environ.get("ARR_BIN_S", "60")); W = float(R0.get("window") or 300) if "window" in R0 else 300.0
print(f"\nBY ARRIVAL TIME ({BIN:.0f} s bins; quality = pooled item mean of the primary metrics)\n| arrival | n | cut | cut rate | mean JCT (s) | quality | benches |\n|---|---|---|---|---|---|---|")
nb = int(math.ceil(max([x["t_arrival"] for x in recs] + [0]) / BIN + 1e-9)) or 1
for k in range(nb):
    g = [x for x in recs if k * BIN <= x["t_arrival"] < (k + 1) * BIN or (k == nb - 1 and x["t_arrival"] == (k + 1) * BIN)]
    if not g: continue
    print(f"| {k*BIN:.0f}–{(k+1)*BIN:.0f} s | {len(g)} | {sum(x['cls']=='timed_out' for x in g)} | {sum(x['cls']=='timed_out' for x in g)/len(g):.2f} | {st.mean([x['jct'] for x in g]):.1f} | {st.mean([x['q'] for x in g]):.3f} | {dict(collections.Counter(x['bench'] for x in g))} |")
# ---------------- model split
print("\nMODEL SPLIT (calls in output files; cut requests may have written no calls)")
for b in B + ["ALL"]: print(f"  {b}: {sml(grp(b))}")
roles = collections.Counter(); [roles.update(x["roles"]) for x in recs]; print("call roles (outputs with calls):", dict(roles))
# gateway log in the replay window (ALL traffic on the serving stack in that window)
t_cut_abs = R0.get("t_cutoff_abs"); t0 = (t_cut_abs - CUT) if t_cut_abs else None
wall = float(R0.get("wall_total") or 0)
gw = collections.Counter(); gwr = collections.Counter(); gw_tok = collections.Counter()
if t0:
    rq = os.path.join(GWLOG, "requests.jsonl")
    if os.path.exists(rq):
        with open(rq) as fh:
            for l in fh:
                try: x = json.loads(l)
                except Exception: continue
                if t0 <= (x.get("ts") or 0) <= t0 + wall:
                    gw[x.get("model")] += 1; gwr[x.get("replica")] += 1; gw_tok[x.get("model")] += ((x.get("usage") or {}).get("completion_tokens") or 0)
    tot = sum(gw.values()) or 1
    print("gateway requests.jsonl in [replay start, +wall] (all traffic on this serving stack):", {k: f"{v} ({v/tot:.1%})" for k, v in sorted(gw.items(), key=lambda kv: str(kv[0]))},
          "| by replica", dict(gwr), "| output tokens", dict(gw_tok))
    print("output-file calls vs gateway calls:", sum(x["ncalls"] for x in recs), "vs", sum(gw.values()))
# ---------------- GPU-s
GPUS_BASE = {"S": 1, "M": 1, "L": 2}; GPUS_EL = {"S_el": 1, "M_el": 1, "L_el": 2}
if t0:
    ev = os.path.join(GWLOG, "events.jsonl"); awake = collections.defaultdict(list); state = {}
    if os.path.exists(ev):
        with open(ev) as fh:
            for l in fh:
                try: x = json.loads(l)
                except Exception: continue
                rp, e, ts = x.get("replica"), x.get("event"), x.get("ts") or 0
                if rp not in GPUS_EL or ts > t0 + wall: continue
                if e == "wake_start": state[rp] = ts
                elif e == "sleep_done" and rp in state: awake[rp].append((state.pop(rp), ts))
        for rp, s0 in state.items(): awake[rp].append((s0, t0 + wall))   # still awake at the end of the window
    el = {rp: sum(max(0.0, min(b_, t0 + wall) - max(a_, t0)) for a_, b_ in iv) * GPUS_EL[rp] for rp, iv in awake.items()}
    el = {k: v for k, v in el.items() if v > 0}; elt = sum(el.values())
    used = [m for m in GPUS_BASE if gwr.get(f"{m}_base", 0) > 0]
    in_use = sum(GPUS_BASE[m] for m in used) * wall + elt; all_base = sum(GPUS_BASE.values()) * wall + elt
    print(f"\nGPU-s (wall {wall:.0f} s): base pools that served calls {used} -> {sum(GPUS_BASE[m] for m in used)} GPUs x wall + elastic {elt:.0f} = {in_use:.0f}; "
          f"all 4 base GPUs x wall + elastic = {all_base:.0f}; elastic by replica {{{', '.join(f'{k}: {v:.0f}' for k, v in el.items())}}}")
    otok = sum(x["tout"] for x in recs)
    if otok: print(f"GPU-s in use per 1k output tokens (output files, {otok/1e3:.0f}k tokens): {in_use / (otok / 1e3):.2f}")
    mon = sorted(glob.glob(f"{O}/_monitor*.jsonl"))
    if mon:
        occ = 0.0; prev = None
        for l in open(mon[-1]):
            try: x = json.loads(l)
            except Exception: continue
            if not (t0 <= x["ts"] <= t0 + wall) or "pools" not in x: prev = x["ts"]; continue
            dt = (x["ts"] - prev) if prev else 5.0; prev = x["ts"]
            for m, p in x["pools"].items():
                if (p.get("gw_inflight") or 0) > 0:
                    occ += dt * sum((GPUS_BASE[m] if n.endswith("_base") else GPUS_EL.get(n, 0)) for n, s_ in p["states"].items() if s_ == "AWAKE")
        print(f"GPU-s occupied (awake pool GPUs while gateway in-flight > 0, monitor {os.path.basename(mon[-1])}): {occ:.0f}")
print("\ncalls/tokens above come from output files; cut stubs carry 0 calls (see the gateway totals).")
print("scored file:", f"{O}/_scored.json", "| score_run md5", hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:8])
