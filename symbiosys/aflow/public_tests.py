"""Public tests for AFlow's Test operator on HumanEval-Pro / MBPP-Pro, derived ONLY from the task prompt text
(the official CodeEval-Pro instruction, bench/codepro/get_task.py). Generic parser, no per-item rules:
  (1) doctest pairs   '>>> f(args)' followed by an expected-value line ('>>> f(args) == y' is handled as inline);
  (2) inline examples 'f(args) <op> expected'  with op in  == => ➞ -> → = 'should return' 'returns' 'should be' ;
  f must be a function defined in the prompt. Each becomes 'assert f(args) == expected' if it parses (ast).
No test data from the datasets (no test_code, no MBPP test_list) is used. Items with no examples get [] (Test = no-op,
AFlow's own convention for problems without public tests, scripts/utils/code.py:22-44)."""
import os as _os
ROOT = _os.environ.get("SYMBIOSYS_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
WORK = _os.environ.get("SYMBIOSYS_WORK", _os.path.join(ROOT, "work"))
import ast, json, re, sys
sys.path.insert(0, f"{ROOT}/bench/codepro"); import get_task as GT
OPS = r"(==>|==|=>|➞|->|→|should return|returns|should be|=)"
def find_call(s, i):
    d = 0
    for j in range(i, len(s)):
        if s[j] == "(": d += 1
        elif s[j] == ")":
            d -= 1
            if d == 0: return j + 1
    return -1
def ok(t):
    try: ast.parse(t); return True
    except Exception: return False
def clean_exp(e):
    e = e.strip().rstrip(",;").strip()
    if e.endswith(".") and not re.search(r"\d\.$", e): e = e[:-1].strip()
    return e
def derive(text):
    names = set(re.findall(r"^\s*def\s+(\w+)\s*\(", text, re.M)); tests = []
    lines = text.split("\n")
    for k, ln in enumerate(lines):
        s = ln.strip().lstrip("#").strip()
        if s.startswith(">>>") and not re.search(OPS.replace("|=)", ")"), s[3:]):
            call = s[3:].strip()
            if k + 1 < len(lines):
                exp = lines[k + 1].strip()
                if exp and not exp.startswith(">>>") and re.match(r"(\w+)\(", call) and re.match(r"(\w+)\(", call).group(1) in names:
                    tests.append(f"assert {call} == {clean_exp(exp)}")
            continue
        if s.startswith(">>>"): s = s[3:].strip()
        for m in re.finditer(r"\b(\w+)\(", s):
            if m.group(1) not in names: continue
            e = find_call(s, m.start(1) + len(m.group(1)))
            if e < 0: continue
            mm = re.match(r"\s*" + OPS + r"\s*(.+)$", s[e:])
            if not mm: continue
            exp = clean_exp(mm.group(2))
            tests.append(f"assert {s[m.start(1):e]} == {exp}")
            break
    out = []
    for t in tests:
        if ok(t) and t not in out: out.append(t)
    return out
if __name__ == "__main__":
    stats = {}
    for bench, ds in (("humaneval_pro", "humaneval"), ("mbpp_pro", "mbpp")):
        src = f"{ROOT}/bench/codepro/data/{bench}.json"
        if not _os.path.exists(src):
            continue
        items = json.load(open(src)); rows = []
        for it in items:
            ins = GT.get_task(bench, int(it["id"]))["instruction"]
            new_ep = (re.findall(r"^\s*def\s+(\w+)\s*\(", it["new_problem"] , re.M) or re.findall(r"^\s*def\s+(\w+)\s*\(", it["raw_problem"], re.M))[-1]
            rows.append({"pro_id": int(it["id"]), "entry_point": new_ep, "test": derive(ins), "source": "parsed_from_prompt"})
        with open(_os.path.join(_os.environ.get("SYMBIOSYS_AFLOW_DIR") or f"{WORK}/upstream/AFlowPro", "data", "datasets", f"{ds}_public_test.jsonl"), "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        stats[bench] = {"n": len(rows), "with_tests": sum(1 for r in rows if r["test"]), "n_tests": sum(len(r["test"]) for r in rows)}
    print(json.dumps(stats))
