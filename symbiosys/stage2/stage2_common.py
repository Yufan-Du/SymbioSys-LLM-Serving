#!/usr/bin/env python3
"""Per-application helpers shared by the Stage II learner: offline items, task text (used only for leakage checks; never
shown to the examiner), official scoring, running and recording one task, round summaries. Same scorers and loaders as the
Stage I learner."""
import json, math, os, subprocess, time, urllib.request
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)
H = os.path.expanduser("~"); V2 = f"{ROOT}/symbiosys/stage1"; S2 = os.path.dirname(os.path.abspath(__file__))
BENCHES = ("bcp", "tp", "bcb", "foqa", "hotpotqa", "humaneval_pro")
TIERS = ("S", "M", "L")
HQ_LOADER = "import sys,json,os; sys.path.insert(0, os.environ['SYMBIOSYS_ROOT'] + '/bench/hotpotqa')"
SCORE = {"humaneval_pro": "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/codepro'); from eval_case import eval_case; print(json.dumps(eval_case('humaneval_pro', int(sys.argv[1]), open(sys.argv[2]).read())))",
         "bcb": "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/bcb'); from eval_case import eval_case; print(json.dumps(eval_case(sys.argv[1], open(sys.argv[2]).read())))",
         "hotpotqa": HQ_LOADER + "; from eval_case import eval_case; print(json.dumps(eval_case(sys.argv[1], open(sys.argv[2]).read())))",
         "bcp": ("import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/bcp'); from eval_case import eval_case; from get_task import gt; r=eval_case(sys.argv[1], open(sys.argv[2]).read()); "
                 "r['gold']=gt()[str(sys.argv[1])]['answer']; print(json.dumps(r, default=str))")}
FOQA_PY = f"{WORK}/venvs/fanoutqa/bin/python"
FOQA_SCORE = ("import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/foqa'); from foqa_common import score, DEV; s=score(sys.argv[1], open(sys.argv[2]).read()); "
              "s['gold']=DEV[sys.argv[1]]['answer']; print(json.dumps(s, default=str))")
BINARY = {b: b not in ("hotpotqa", "foqa", "tp") for b in BENCHES}
TOL_ITEMS = 1.0


def items(bench):
    return open(f"{ROOT}/bench/splits/offline/{bench}.txt").read().split()


def log(path, *a):
    s = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(path, "a") as f:
        f.write(s + "\n")


_TASK = {}
def task_text(bench, iid):
    """ONLY for the leakage gate on learned artefacts (no artefact may contain item text); never passed to the examiner."""
    k = (bench, iid)
    if k not in _TASK:
        if bench == "tp":
            _TASK[k] = json.load(open(f"{WORK}/data/travelplanner/train/travelplanner_train_dataset.json"))[int(iid[1:])]["query"]
        elif bench == "bcb":
            _TASK[k] = json.loads(subprocess.run(["python3", f"{ROOT}/bench/bcb/get_task.py", iid], capture_output=True, text=True, check=True).stdout)["user"]
        elif bench == "hotpotqa":
            t = json.loads(subprocess.run(["python3", "-c", HQ_LOADER + "; from get_task import get_task; print(json.dumps(get_task(sys.argv[1])))", iid], capture_output=True, text=True, check=True).stdout)
            _TASK[k] = t["user"]
        elif bench == "bcp":
            _TASK[k] = json.loads(subprocess.run(["python3", "-c", "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/bcp'); from get_task import get_task; print(json.dumps(get_task(sys.argv[1])['user']))", iid], capture_output=True, text=True, check=True).stdout)
        elif bench == "foqa":
            _TASK[k] = json.loads(subprocess.run([FOQA_PY, "-c", "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/foqa'); from get_task import get_task; print(json.dumps(get_task(sys.argv[1])['user']))", iid], capture_output=True, text=True, check=True, cwd=f"{ROOT}/bench/foqa").stdout)
        else:
            _TASK[k] = json.loads(subprocess.run(["python3", "-c", "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/codepro'); from get_task import get_task; print(json.dumps(get_task('humaneval_pro', int(sys.argv[1]))['user']))", iid], capture_output=True, text=True, check=True).stdout)
    return _TASK[k]


def score_case(bench, iid, out, d):
    if bench == "tp":
        sf = out + ".score.json"
        if not os.path.exists(sf):
            req = urllib.request.Request("http://127.0.0.1:8097/score", json.dumps({"case": iid, "text": d.get("answer_text") or ""}).encode(), {"Content-Type": "application/json"})
            json.dump(json.loads(urllib.request.urlopen(req, timeout=1800).read()), open(sf, "w"))
        r = json.load(open(sf))
        return (1.0 if r.get("final") else 0.0), {"micro": r.get("micro"), "failed": sorted({x.split(":")[0] for x in (r.get("failed") or [])})}
    f = out + ".ans.txt"; open(f, "w").write(d.get("answer_text") or "")
    if bench == "foqa":
        r = json.loads(subprocess.run([FOQA_PY, "-c", FOQA_SCORE, iid, f], capture_output=True, text=True, timeout=900, cwd=f"{ROOT}/bench/foqa").stdout.strip().splitlines()[-1])
        return float(r["loose"]), {"loose": r["loose"], "strict": r["strict"]}
    r = json.loads(subprocess.run(["python3", "-c", SCORE[bench], iid, f], capture_output=True, text=True, timeout=900).stdout.strip().splitlines()[-1])
    p = float(r["score"]) if r.get("score") is not None else (1.0 if r.get("pass") else 0.0)
    return p, dict(r.get("detail") or {})


import re as _re
CV_TOKENS = ("normal", "consider offloading", "offload more", "slowdown", "in_flight", "in flight", "prefill", "idle", "busy", "slow", "loaded", "queue", "waiting", "review", "verification", "digest", "cap", "default", "keep", "kept", "move", "moved", "offload", "quality", "latency", "short", "long", "context", "rule")
def reason_cv(txt, bench):
    """controlled-vocabulary projection of the composer's free-text reason: pool letters, band names, step names, rule numbers,
    load words and numbers only — nothing that can carry task text; the raw reason stays in the case file"""
    if not txt: return ""
    t = str(txt); keep = []
    steps = {"gather", "digest", "decompose", "recall", "answer", "ensemble", "review", "plan", "generate", "test", "fail_resample", "extra_actions", "read_docs", "query_fanout"}
    for w in _re.findall(r"[A-Za-z_]+|\d+(?:\.\d+)?x?", t):
        lw = w.lower()
        if w in ("S", "M", "L") or lw in steps or lw in CV_TOKENS or _re.fullmatch(r"\d+(?:\.\d+)?x?", w): keep.append(w)
    low = t.lower()
    for ph in ("consider offloading", "offload more", "in flight"):
        if ph in low and ph not in " ".join(keep).lower(): keep.append(ph)
    return " ".join(keep)[:200]


def case_record(bench, iid, out, d, p, det):
    """one item's record: official outcome + per-step telemetry (served tier, slowdown at dispatch, tokens, latency) for the examiner."""
    c = d.get("calls") or []; meta = d.get("meta") or {}; tr = meta.get("traj") or {}; s2 = tr.get("s2") or {}; plan = tr.get("plan") or {}
    dec = dict(s2.get("decisions") or {})
    if dec:
        dec["reason_cv"] = reason_cv(dec.pop("reason", None), bench)
        for k in ("cf_plan", "repeat_plan"):
            if isinstance(dec.get(k), dict): dec[k] = {kk: vv for kk, vv in dec[k].items() if kk != "reason"}
    rec = {"item": iid, "pass": int(p >= 1.0), "score": round(p, 4), "status": d.get("status"), "calls": len(c), "in": sum(x.get("in", 0) for x in c), "out": sum(x.get("out", 0) for x in c),
           "wall": d.get("wall_s"), "tiers": {t: sum(1 for x in c if x.get("tier") == t and not str(x.get("step") or "").startswith("composer")) for t in TIERS},
           "decision_calls": sum(1 for x in c if str(x.get("step") or "").startswith("composer")), "decision_calls_tiers": {t: sum(1 for x in c if x.get("tier") == t and str(x.get("step") or "").startswith("composer")) for t in TIERS},
           "steps": [{"step": x.get("step"), "tier": x.get("tier"), "served": x.get("model"), "in": x.get("in"), "out": x.get("out"), "lat_s": x.get("t"), "finish": x.get("finish"), "decision": str(x.get("step") or "").startswith("composer")} for x in c],
           "dispatch": s2.get("steps") or [], "decisions": dec or None, "table_at_start": s2.get("price_table"), "band_at_start": (s2.get("snapshot") or {}).get("band"),
           "slowdown_at_start": (s2.get("snapshot") or {}).get("slowdown"), "policy": s2.get("policy"), "composer_parsed": plan.get("parsed"), "composer_tier": s2.get("composer_tier"),
           "params": {k: v for k, v in plan.items() if k not in ("parsed", "reason", "matched_rules")}}
    if bench == "tp":
        rec["score"] = round(float(det.get("micro") or 0.0), 4); rec["failed_constraints"] = det.get("failed")
    if det.get("score_error"): rec["score_error"] = det["score_error"][:120]
    rec["answer_chars"] = len(d.get("answer_text") or "")
    rec["runaway"] = [f"{x.get('step')}@{x.get('tier')}" for x in c if x.get("finish") == "length" and not str(x.get("step") or "").startswith("composer")] + (["judge_context"] if det.get("score_error") else [])
    return rec


def run_case(bench, script, iid, out, env, log_path=None):
    for attempt in range(3):
        if not os.path.exists(out):
            subprocess.run([script, bench, iid, out], env=env, timeout=5400)
        if os.path.exists(out):
            try:
                d = json.load(open(out)); break
            except Exception:
                os.remove(out)
        time.sleep(5)
    else:
        if log_path: log(log_path, "ERROR: case", bench, iid, "produced no output in", out)
        return {"item": iid, "pass": 0, "score": 0.0, "status": "error:no_output", "calls": 0, "in": 0, "out": 0, "wall": None, "tiers": {}, "steps": [], "dispatch": []}
    try:
        p, det = score_case(bench, iid, out, d)
    except Exception as e:
        if log_path: log(log_path, "ERROR: scoring", bench, iid, repr(e)[:200])
        p, det = 0.0, {"score_error": repr(e)[:200]}
    return case_record(bench, iid, out, d, p, det)


def summ(recs):
    walls = sorted((r["wall"] or 0) for r in recs) or [0]
    return {"pass": sum(r["pass"] for r in recs), "score": round(sum(r.get("score", r["pass"]) for r in recs), 3), "n": len(recs), "calls": sum(r["calls"] for r in recs),
            "tok_in": sum(r["in"] for r in recs), "tok_out": sum(r["out"] for r in recs), "tier_calls": {t: sum((r.get("tiers") or {}).get(t, 0) for r in recs) for t in TIERS},
            "decision_calls": sum(r.get("decision_calls") or 0 for r in recs), "decision_calls_tiers": {t: sum((r.get("decision_calls_tiers") or {}).get(t, 0) for r in recs) for t in TIERS},
            "mean_wall": round(sum(walls) / len(walls), 2), "p90_wall": round(walls[min(len(walls) - 1, int(math.ceil(0.9 * len(walls))) - 1)], 2),
            "errors": sum(1 for r in recs if r["status"] != "completed")}


def quality_ok(cand, base, bench):
    """feasibility: candidate's bench quality >= baseline's under the SAME condition - 5 % absolute (= TOL_ITEMS of 20).
    Binary benches compare pass counts; F1/loose/micro benches compare score sums (same 20-item scale)."""
    key = "pass" if BINARY[bench] else "score"
    return (cand[key] >= base[key] - TOL_ITEMS), key, cand[key], base[key]


def recount_dir(d, bench):
    """rebuild the records' tier/steps/decision fields from the case files (scores kept) after a counting fix; rewrites round.json"""
    f = f"{d}/round.json"
    if not os.path.exists(f): return None
    R = json.load(open(f)); recs = []
    for r in R["records"]:
        cf = f"{d}/{r['item'].replace('/', '_')}.json"
        if not os.path.exists(cf): recs.append(r); continue
        dd = json.load(open(cf)); nr = case_record(bench, r["item"], cf, dd, r.get("score", r["pass"]) if not BINARY[bench] else float(r["pass"]), {"score_error": r.get("score_error")} if r.get("score_error") else {})
        nr["pass"] = r["pass"]; nr["score"] = r["score"]
        for k in ("failed_constraints", "micro"):
            if k in r: nr[k] = r[k]
        recs.append(nr)
    sm = summ(recs); sm.update({k: R["summary"][k] for k in ("round_wall_s", "condition", "policy") if k in R["summary"]}); sm["recounted"] = "flow-step tiers only; decision calls separate"
    json.dump({"summary": sm, "records": recs}, open(f, "w"), indent=1); return sm
