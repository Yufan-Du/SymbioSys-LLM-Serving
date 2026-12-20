"""Scorer controls for BigCodeBench: canonical solutions must pass, empty and stub answers must fail.
Runs over the offline + eval ids in bench/splits and writes controls_bcb.json to the current directory."""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_case import eval_case, items
SPL = os.path.join(HERE, "..", "splits")
ids = [i if i.startswith("BigCodeBench/") else "BigCodeBench/" + i
       for s in ("offline", "eval") for i in open(os.path.join(SPL, s, "bcb.txt")).read().split()]
can = lambda i: "```python\n" + items()[i]["complete_prompt"] + items()[i]["canonical_solution"] + "\n```"
with ThreadPoolExecutor(12) as ex:
    pos = list(ex.map(lambda i: eval_case(i, can(i)), ids))
    neg = list(ex.map(lambda i: eval_case(i, ""), ids))
    stub = list(ex.map(lambda i: eval_case(i, "```python\n" + items()[i]["code_prompt"] + "\n    pass\n```"), ids))
out = {"n": len(ids), "canonical_pass": sum(r["pass"] for r in pos), "empty_pass": sum(r["pass"] for r in neg), "stub_pass": sum(r["pass"] for r in stub),
       "canonical_fail": [(r["detail"]["item_id"], r["detail"]["status"]) for r in pos if not r["pass"]],
       "stub_pass_ids": [r["detail"]["item_id"] for r in stub if r["pass"]]}
json.dump(out, open("controls_bcb.json", "w"), indent=1)
print(json.dumps(out)[:3000])
