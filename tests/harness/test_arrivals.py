"""CPU-only checks of the shipped arrival files and the generator (no serving stack needed)."""
import collections, hashlib, json, os, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(ROOT, "harness", "arrivals")

def load(n): return json.load(open(os.path.join(A, n)))

def test_shipped_files():
    for name, n, lam in [("arrivals_light_300.json", 300, 1.0), ("arrivals_medium_600.json", 600, 2.0), ("arrivals_heavy_900.json", 900, 3.0)]:
        d = load(name); arr = d["arrivals"]
        assert len(arr) == d["n_total"] == n and d["lambda"] == lam and d["window"] == 300
        assert d["sha1"] == hashlib.sha1(json.dumps(arr, sort_keys=True).encode()).hexdigest()
        assert all(arr[i]["t"] <= arr[i + 1]["t"] for i in range(n - 1)) and 0 <= arr[0]["t"] and arr[-1]["t"] < 300
        assert sorted(x["idx"] for x in arr) == list(range(n))
        assert set(collections.Counter(x["bench"] for x in arr).values()) == {n // 6}
        assert all(set(x) <= {"t", "bench", "case_id", "idx", "repeat"} for x in arr)

def test_medium_is_the_eval_split():
    by = collections.defaultdict(set)
    for x in load("arrivals_medium_600.json")["arrivals"]: by[x["bench"]].add(x["case_id"])
    for b, s in by.items():
        f = os.path.join(ROOT, "bench", "splits", "eval", f"{b}.txt")
        if os.path.exists(f): assert s == {l.strip() for l in open(f) if l.strip()}, b

def test_derive_reproduces_light_and_heavy():
    with tempfile.TemporaryDirectory() as t:
        for lv, name in [("light", "arrivals_light_300.json"), ("heavy", "arrivals_heavy_900.json")]:
            out = os.path.join(t, f"{lv}.json")
            subprocess.run([sys.executable, os.path.join(A, "make_arrivals.py"), "derive", "--source", os.path.join(A, "arrivals_medium_600.json"),
                            "--level", lv, "--out", out], check=True, capture_output=True)
            assert json.load(open(out))["arrivals"] == load(name)["arrivals"]

if __name__ == "__main__":
    for f in (test_shipped_files, test_medium_is_the_eval_split, test_derive_reproduces_light_and_heavy): f(); print("ok", f.__name__)
