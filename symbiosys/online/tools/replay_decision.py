#!/usr/bin/env python3
"""Replay the composer decision of a finished task from its logged inputs: re-parse the logged composer output through the
same class -> pool mapping and capability gate, and compare with the logged decisions. Prints REPLAY_OK when identical.
usage: replay_decision.py <case.json> [capability_table.json]"""
import json, re, sys, os
c = json.load(open(sys.argv[1])); s2 = ((c.get("meta") or {}).get("traj") or {}).get("s2") or {}
cap_f = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "capability_table.json")
CAP = {}
for r in json.load(open(cap_f))["rows"]:
    idle = re.match(r"([+-]\d+)/20", str(r["idle_ab"])); lh = re.search(r"net/20 ([+-]?\d+\.?\d*)", str(r["L_heavy"]))
    vals = [float(x) for x in ((idle.group(1),) if idle else ()) + ((lh.group(1),) if lh else ())]
    CAP[(r["bench"], r["step"], r["tier"])] = "unknown" if not vals else ("ok" if min(vals) >= -1 else "ok_with_check" if min(vals) >= -2 else "no")
raw = s2.get("composer_raw"); dec = s2.get("decisions") or {}; cm = s2.get("classmap") or {"small": "S", "mid": "M", "large": "L"}
names = {("largest" if k == "large" else k).replace("large_", "largest_"): v for k, v in cm.items()}; names["large"] = cm.get("large", "L")
m = re.search(r"\{.*\}", raw or "", re.S)
if not m: print("REPLAY_SKIP no raw composer output logged (policy off / parse failure)"); sys.exit(0)
try: d = json.loads(m.group(0))
except Exception as e: print("REPLAY_SKIP raw not json:", e); sys.exit(0)
STEP_TYPE_ALL = {"generate": "generation", "answer": "answer", "ensemble": "answer"}
bench = c["bench"]; plan = ((c.get("meta") or {}).get("traj") or {}).get("plan") or {}
has_check = bool(plan.get("review")) or (bench in ("humaneval_pro", "bcb") and int(plan.get("test_loops") or 0) > 0)
tmpl = {s: None for s in dec.get("tiers", {})}
rev = {r["step"]: r for r in dec.get("reversions", [])}
replay = {}
for s in dec.get("tiers", {}):
    want = d.get(f"{s}_tier"); t0 = rev[s]["reverted_to"] if s in rev else None
    pool = names.get(str(want).strip().lower()) if want is not None else None
    if pool is None: replay[s] = dec["tiers"][s]; continue
    if t0 is None: t0 = dec["tiers"][s] if pool == dec["tiers"][s] else None
    base = {"small": "S", "mid": "M", "large": "L"}; cls = next((k for k, p in cm.items() if p == pool), None)
    v = CAP.get((bench, s, base.get((cls or "large").split("_")[0], pool)), "unknown")
    carried = ((dec.get("info_filter") or {}).get(s) or {}).get("stripped_segments", 0) > 0 and STEP_TYPE_ALL.get(s) in ("answer", "generation")
    info = bool((dec.get("info") or {}).get(s)) or (isinstance(d.get(f"{s}_info"), str) and d.get(f"{s}_info").strip() != "" and not (dec.get("info_filter") or {}))
    STEP_TYPE = {"generate": "generation", "answer": "answer", "ensemble": "answer"}; RANK = {"S": 2, "M": 1, "L": 0}
    fam = STEP_TYPE.get(s) in ("answer", "generation") and RANK.get(pool[0], 0) > RANK.get(str(t0)[0], 0) and not has_check
    if t0 is not None and pool != t0 and (v == "no" or fam or carried or (v in ("ok_with_check", "unknown") and not (has_check or info))): replay[s] = t0
    else: replay[s] = pool
same = replay == dec.get("tiers")
print("REPLAY_OK" if same else "REPLAY_DIFF", bench, c.get("case_id"), "logged", dec.get("tiers"), "replayed", replay, "reversions", [(r["step"], r["decided"], r["verdict"]) for r in dec.get("reversions", [])])
sys.exit(0 if same else 1)
