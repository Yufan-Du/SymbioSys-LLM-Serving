"""TravelPlanner scoring for score_run.py, run with the TravelPlanner venv ($SYMBIOSYS_WORK/venvs/travelplanner). Same chain as
bench/tp/evaluate.py (imported): parser = Qwen3-32B 'judge' :8105 (thinking off, T=0, the official plan-to-JSON prefix),
checker = official evaluation/{commonsense,hard}_constraint.py, aggregation = the line-for-line port of the official eval_score.
Per item: delivered / parsed / commonsense pass / hard pass / FINAL pass. Run level: the official aggregate over ALL items of the run
(cut, error and empty items enter as undelivered plans, i.e. wrong), incl. commonsense and hard constraint MICRO pass rates.
An item whose OFFICIAL checker raises while parsing its plan (e.g. commonsense_constraint.is_valid_information_in_sandbox ValueError
"transportation ... can not be parsed") = delivered, parsed, cs_pass False, hard_pass False, final False, i.e. the same outcome as a wrong
plan. The exception is logged per item (checker_error) and listed in the output (checker_raised). For the run-level official aggregate
such a plan is substituted by None (undelivered) so that the official aggregation code can run: final / cs / hard pass rates are
unaffected (all False either way); only the Delivery Rate counts it as undelivered.
usage: <TP venv python> tp_score.py <in.json: [{key, case, text}]> <out.json> <cache.json>"""
import json, os, sys, hashlib, concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(HERE))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
TPD = os.path.join(ROOT, "bench", "tp"); sys.path.insert(0, TPD)
import evaluate as EV   # chdirs into the upstream TravelPlanner/evaluation
inp, outp, cachep = sys.argv[1], sys.argv[2], sys.argv[3]
X = json.load(open(inp))
DS = os.path.join(WORK, "data", "travelplanner")
TR = json.load(open(f"{DS}/train/travelplanner_train_dataset.json")); VA = json.load(open(f"{DS}/validation/travelplanner_validation_dataset.json"))
def qd(c): c = str(c); return TR[int(c[1:])] if c.startswith("t") else VA[int(c)]
cache = json.load(open(cachep)) if os.path.exists(cachep) else {}
key = lambda t: hashlib.sha1((t or "").encode()).hexdigest()
todo = sorted({key(x["text"]): x["text"] for x in X if (x["text"] or "").strip() and key(x["text"]) not in cache}.items())
with cf.ThreadPoolExecutor(8) as ex:
    for (k, t), (plan, raw) in zip(todo, ex.map(lambda kt: EV.parse(kt[1]), todo)):
        cache[k] = {"plan": plan, "parser_raw": raw}
json.dump(cache, open(cachep, "w"), ensure_ascii=False)
plans = [cache[key(x["text"])]["plan"] if (x["text"] or "").strip() else None for x in X]
per_item = []; raised = []; agg_plans = list(plans)
for i, (x, p) in enumerate(zip(X, plans)):
    try:
        res, per = EV.official_aggregate([qd(x["case"])], [p])
        per_item.append({"key": x["key"], "case": x["case"], "delivered": per[0]["delivered"], "parsed": p is not None, "cs_pass": per[0]["cs_pass"],
                         "hard_pass": per[0]["hard_pass"], "final": bool(per[0]["final"]),
                         "cs_micro": res["Commonsense Constraint Micro Pass Rate"], "hard_micro": res["Hard Constraint Micro Pass Rate"]})
    except Exception as e:   # official checker raised on this plan -> wrong plan (delivered, all constraints failed)
        err = f"{type(e).__name__}: {e}"[:300]; raised.append({"key": x["key"], "case": x["case"], "error": err}); agg_plans[i] = None
        print(f"CHECKER_RAISED case {x['case']} key {x['key']}: {err}", file=sys.stderr)
        per_item.append({"key": x["key"], "case": x["case"], "delivered": p is not None, "parsed": p is not None, "cs_pass": False, "hard_pass": False,
                         "final": False, "cs_micro": None, "hard_micro": None, "checker_error": err})
agg = None
if X:
    agg, _ = EV.official_aggregate([qd(x["case"]) for x in X], agg_plans)
json.dump({"per_item": per_item, "aggregate": agg, "checker_raised": raised, "parse_fail_on_nonempty": sum(1 for x, p in zip(X, plans) if (x["text"] or "").strip() and p is None),
           "evaluate_md5": hashlib.md5(open(f"{TPD}/evaluate.py", "rb").read()).hexdigest(), "parser": [EV.PURL, EV.PMODEL]},
          open(outp, "w"), indent=1, default=str)
