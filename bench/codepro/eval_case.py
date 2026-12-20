#!/usr/bin/env python3
"""Shared per-case evaluator for HumanEval-Pro / MBPP-Pro, faithful to the official
CodeEval-Pro pipeline (github.com/CodeEval-Pro/CodeEval-Pro @36f292e):

  extraction  = eval/run_api.py:100-111   text.split('```python',1)[-1]; cut at first '```'
  sanitized   = eval/santize.py:6-15      post_process_humaneval (cut at 'if __name__' / '# Test' / '# Example ')
  program     = HF evaluate code_eval:    candidate + "\\n" + test_code   (harness.py uses 'solution' as-is)
  execution   = HF code_eval execute.py   check_correctness(timeout=3.0) -- vendored verbatim in codeeval_execute.py
                (fork + reliability_guard + tempdir + swallow_io + 3 s signal alarm, join timeout+1)
  official score = max(pass@1 raw, pass@1 sanitized)  (README: "We use the higher score")

Per-case "pass" = pass_raw OR pass_sanitized (per-item OR; >= the official aggregate max, differs only if the
two variants disagree in opposite directions on different items; both flags are reported so aggregators can
compute the exact official max-of-aggregates).

Only adaptation (transport, rule (a)): if the text contains a reasoning block, everything up to the last
'</think>' is dropped before extraction (official API models return no reasoning in content).

Usage:  python eval_case.py <humaneval_pro|mbpp_pro> <item_id> <answer_text_file>
        from eval_case import eval_case; eval_case(bench, item_id, text) -> dict
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = {"humaneval_pro": os.path.join(HERE, "data", "humaneval_pro.json"),
        "mbpp_pro": os.path.join(HERE, "data", "mbpp_pro.json"),
        "bigcodebench_lite_pro": os.path.join(HERE, "data", "bigcodebench_lite_pro.json")}
BCB_SITE = os.path.join(HERE, "bcb_site")   # numpy/pandas/sklearn/... for BigCodeBench-Lite-Pro (pip --target)
BCB_TIMEOUT = 30.0  # official harness.py:58 run_generated_py_file (subprocess, timeout=30) used for bigcodebench_lite_pro
ALIASES = {"humaneval-pro": "humaneval_pro", "mbpp-pro": "mbpp_pro", "humanevalpro": "humaneval_pro",
           "mbpppro": "mbpp_pro",
           "bigcodebench-lite-pro": "bigcodebench_lite_pro", "bcb_lite_pro": "bigcodebench_lite_pro"}
TIMEOUT = 3.0           # HF code_eval default, used by official harness.py (evaluation() passes no timeout)
RUNNER_PY = os.environ.get("CODEPRO_EVAL_PYTHON", "python3.10")   # Python 3.10, matches the official conda env
_CACHE = {}


def norm_bench(b):
    b = b.strip().lower()
    return ALIASES.get(b, b)


def load_items(bench):
    bench = norm_bench(bench)
    if bench not in _CACHE:
        _CACHE[bench] = {_key(bench, d["id"]): d for d in json.load(open(DATA[bench]))}
    return _CACHE[bench]


def _key(bench, item_id):
    if norm_bench(bench) == "bigcodebench_lite_pro":
        item_id = str(item_id)
        return item_id if item_id.startswith("BigCodeBench/") else "BigCodeBench/" + item_id
    return int(item_id)


def get_item(bench, item_id):
    return load_items(bench)[_key(bench, item_id)]


def strip_reasoning(text):
    if text and "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text or ""


def extract_code(text):
    """eval/run_api.py:100-111 verbatim logic."""
    completion = text.split('```python', 1)[-1]
    index = completion.find("```")
    return completion[: index if index != -1 else len(completion)]


def post_process_humaneval(output):
    """eval/santize.py:6-15 verbatim (note the trailing space in '# Example ')."""
    if 'if __name__' in output:
        output = output.split('if __name__', 1)[0]
    elif '# Test' in output:
        output = output.split('# Test', 1)[0]
    elif '# Example' in output:
        output = output.split('# Example ', 1)[0]
    return output


def _run(program, timeout=TIMEOUT):
    """Execute in a fresh sandboxed interpreter via the vendored HF check_correctness."""
    code = ("import sys,json; sys.path.insert(0,%r); from codeeval_execute import check_correctness;"
            "p=sys.stdin.read(); r=check_correctness(p,%r,0,0); print(json.dumps({'passed':r['passed'],'result':r['result']}))"
            % (HERE, float(timeout)))
    try:
        cp = subprocess.run([RUNNER_PY, "-c", code], input=program, capture_output=True, text=True,
                            timeout=timeout + 30, cwd="/tmp", env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"})
        line = [l for l in cp.stdout.strip().splitlines() if l.startswith("{")]
        if not line:
            return {"passed": False, "result": "runner error: " + cp.stderr[-500:]}
        return json.loads(line[-1])
    except subprocess.TimeoutExpired:
        return {"passed": False, "result": "timed out (outer)"}


def _run_bcb(program):
    """Official harness.py:28-80 path for bigcodebench_lite_pro: file = code.replace(TAB, 4 spaces) + NL + test;
    `python file` with timeout 30 s; Passed iff exit code 0."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="bcb_") as td:
        fp = os.path.join(td, "gen_0.py")
        open(fp, "w").write(program)
        env = {"PATH": "/usr/bin:/bin", "HOME": td, "PYTHONPATH": BCB_SITE, "MPLBACKEND": "Agg"}
        try:
            cp = subprocess.run([RUNNER_PY, fp], capture_output=True, text=True, timeout=BCB_TIMEOUT, cwd=td, env=env)
        except subprocess.TimeoutExpired:
            return {"passed": False, "result": "Timeout"}
        if cp.returncode == 0:
            return {"passed": True, "result": "passed"}
        err = cp.stderr.strip().splitlines()
        return {"passed": False, "result": "failed: " + (err[-1] if err else "rc=%d" % cp.returncode)[:300]}


def eval_case(bench, item_id, text):
    bench = norm_bench(bench)
    item = get_item(bench, item_id)
    body = strip_reasoning(text if isinstance(text, str) else "")
    raw = extract_code(body)
    san = post_process_humaneval(raw)
    test = item["test_code"]
    if bench == "bigcodebench_lite_pro":
        run = lambda code: _run_bcb(code.replace("\t", "    ") + "\n" + test)
    else:
        run = lambda code: _run(code + "\n" + test)
    r_raw = run(raw) if raw.strip() else {"passed": False, "result": "empty code"}
    if san == raw:
        r_san = r_raw
    else:
        r_san = run(san) if san.strip() else {"passed": False, "result": "empty code"}
    return {"pass": bool(r_raw["passed"] or r_san["passed"]),
            "detail": {"bench": bench, "item_id": _key(bench, item_id),
                       "pass_raw": bool(r_raw["passed"]), "result_raw": r_raw["result"],
                       "pass_sanitized": bool(r_san["passed"]), "result_sanitized": r_san["result"],
                       "code_chars": len(raw),
                       "timeout_s": BCB_TIMEOUT if bench == "bigcodebench_lite_pro" else TIMEOUT}}


def canonical_text(bench, item_id):
    d = get_item(bench, item_id)
    return d["raw_problem"] + d["raw_solution"] + d["new_problem"] + d["new_solution"]  # harness.py gt_code


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__); sys.exit(2)
    b, i, f = sys.argv[1:]
    txt = sys.stdin.read() if f == "-" else open(f, encoding="utf-8", errors="replace").read()
    print(json.dumps(eval_case(b, i, txt)))
