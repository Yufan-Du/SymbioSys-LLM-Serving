#!/usr/bin/env python3
"""Shared per-case evaluator for BigCodeBench full (bigcode/bigcodebench v0.1.4, 1140 tasks; Instruct split), faithful to the
official harness (github.com/bigcode-project/bigcodebench @09dd993, cloned in ./official, imported unmodified):
  answer -> bigcodebench.sanitize.sanitize(text, entry_point)            (generate.py:112, chat models)
  calibrated (evaluate.py default calibrated=True): solution = code_prompt + "\\n    pass\\n" + sanitized  (evaluate.py:305-306)
  execution: bigcodebench.eval.untrusted_check(solution, test, entry_point, max_as_limit=30*1024, max_data_limit=30*1024,
             max_stack_limit=10, min_time_limit=1, gt_time_limit=20) -> pass iff status == "pass"   (evaluate.py:117-133, 300-320)
  timeout = max(BIGCODEBENCH_TIMEOUT_PER_TASK=240 s, min/gt limits) + 1 (eval/__init__.py:181-182), as official.
  gt_time_limit: official uses the measured ground-truth time (or 20 if 0); it only matters if > 240 s, so the
  effective timeout is identical.
Libraries: official Requirements/requirements-eval.txt installed with pip --target into ./site (+ ./site_tools for
sanitize's tree_sitter/pqdm). The 'datasets' import pulled in via bigcodebench.data is stubbed (only used for downloads).
Runs in a Python 3.10 interpreter ($BCB_EVAL_PYTHON, default python3.10) in a fresh subprocess per case (importable from any venv).
CLI: python3 eval_case.py <task_id|number> <answer_file|->     Import: eval_case(task_id, text)"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("BCB_EVAL_PYTHON", "python3.10")
MODE = os.environ.get("BCBH_MODE", "docker")          # "docker" (official image, default) or "local" (pip --target site)
IMAGE = "bigcodebench/bigcodebench-evaluate:latest"
_D = None
def items():
    global _D
    if _D is None:
        D = {}
        for l in open(os.path.join(HERE, "data", "bcb.jsonl")): r = json.loads(l); D[r["task_id"]] = r
        _D = D  # assign only when complete (thread-safe lazy load)
    return _D
def _tid(i):
    s = str(i).strip(); return s if s.startswith("BigCodeBench/") else "BigCodeBench/" + s
def get_item(i): return items()[_tid(i)]
RUNNER = r'''
import sys, json, types, os
d = types.ModuleType("datasets"); d.load_dataset = None; sys.modules["datasets"] = d
from bigcodebench.sanitize import sanitize
from bigcodebench.eval import untrusted_check
it, text = json.loads(sys.stdin.read())
san = sanitize(text, it["entry_point"])
sol = it["code_prompt"] + "\n    pass\n" + san
stat, details = untrusted_check(sol, it["test"], it["entry_point"], 30*1024, 30*1024, 10, 1, 20)
print("@@RESULT@@" + json.dumps({"status": stat, "details": {k: str(v)[:300] for k, v in dict(details).items()}, "sanitized_chars": len(san)}))
'''
def eval_case(*args):
    if len(args) == 3: args = args[1:]
    i, text = args
    it = get_item(i); t = text or ""
    if "</think>" in t: t = t.rsplit("</think>", 1)[1]
    if not t.strip():
        return {"pass": False, "score": 0.0, "detail": {"bench": "bcb", "item_id": it["task_id"], "status": "empty"}}
    with tempfile.TemporaryDirectory(prefix="bcb_") as td:
        if MODE == "docker":
            # official evaluation image (bigcodebench/bigcodebench-evaluate: python 3.10 + requirements-eval.txt), with the
            # harness code of the pinned commit mounted read-only; one fresh container per case.
            cmd = ["docker", "run", "--rm", "-i", "-v", os.path.realpath(os.path.join(HERE, "official")) + ":/bcb:ro", "-e", "PYTHONPATH=/bcb",
                   "-e", "MPLBACKEND=Agg", "-w", "/tmp", "--entrypoint", "python3", IMAGE, "-c", RUNNER]
            env = None
        else:
            cmd = [PY, "-c", RUNNER]
            env = {"PATH": "/usr/bin:/bin", "HOME": td, "MPLBACKEND": "Agg",
                   "PYTHONPATH": ":".join([os.path.join(HERE, "site"), os.path.join(HERE, "site_tools"), os.path.join(HERE, "official")])}
        try:
            cp = subprocess.run(cmd, input=json.dumps([it, t]), capture_output=True, text=True, timeout=600, cwd=td, env=env)
            line = [l for l in cp.stdout.splitlines() if l.startswith("@@RESULT@@")]
            r = json.loads(line[-1][10:]) if line else {"status": "runner_error", "details": {"stderr": cp.stderr[-500:]}}
        except subprocess.TimeoutExpired:
            r = {"status": "timeout(outer 600s)", "details": {}}
    ok = r["status"] == "pass"
    return {"pass": ok, "score": float(ok), "detail": dict(r, bench="bcbhard", item_id=it["task_id"])}
if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3: a = a[1:]
    txt = sys.stdin.read() if a[1] == "-" else open(a[1], encoding="utf-8", errors="replace").read()
    print(json.dumps(eval_case(a[0], txt)))
