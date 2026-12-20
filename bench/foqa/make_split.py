"""Stratified split of the FanOutQA dev set (v1.3.0, 310 questions) into an offline pool (100) and an evaluation pool (210).
Stratum = primary category (the question's category with the highest dev-wide frequency; categories with <15 dev questions -> Other).
Proportional allocation per stratum (largest remainder), random.Random(SEED). The 20 offline-learning ids
(bench/splits/offline/foqa.txt) are a stratified draw from the offline pool; the 100 evaluation ids (bench/splits/eval/foqa.txt)
are drawn from the evaluation pool. usage: make_split.py [out.json]"""
import json, os, random, collections, statistics, hashlib, sys
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(WORK, "data", "fanoutqa", "dev_split.json")
SEED = 20261014
d = json.load(open(os.path.join(WORK, "data", "fanoutqa", "fanout-final-dev.json")))
freq = collections.Counter(c for q in d for c in q["categories"])
major = {c for c, n in freq.items() if n >= 15}
def stratum(q):
    c = max(q["categories"], key=lambda c: (freq[c], c))
    return c if c in major else "Other"
def leaves(s): return sum(leaves(x) for x in s["decomposition"]) if s["decomposition"] else 1
rng = random.Random(SEED)
by = collections.defaultdict(list)
for q in sorted(d, key=lambda q: q["id"]): by[stratum(q)].append(q["id"])
N_OFF = 100
quota = {s: N_OFF * len(v) / len(d) for s, v in by.items()}
alloc = {s: int(x) for s, x in quota.items()}
for s in sorted(quota, key=lambda s: (-(quota[s] - alloc[s]), s))[: N_OFF - sum(alloc.values())]: alloc[s] += 1
off, ev = [], []
for s in sorted(by):
    ids = by[s][:]; rng.shuffle(ids); off += ids[: alloc[s]]; ev += ids[alloc[s]:]
pilot = rng.sample(sorted(off), 20)
L = {q["id"]: leaves(q) for q in d}
out = {"seed": SEED, "source": "fanout-final-dev.json (fanoutqa 1.3.0, repo 989f4c4)", "strata_alloc_off": alloc,
       "d_off": sorted(off), "eval": sorted(ev), "pilot20": pilot}
json.dump(out, open(OUT, "w"), indent=1)
print("alloc", alloc); print("sizes", len(off), len(ev), len(pilot), "overlap", len(set(off) & set(ev)), "pilot_in_eval", len(set(pilot) & set(ev)))
for name, ids in [("off", off), ("eval", ev), ("pilot", pilot)]:
    print(name, "mean leaves %.2f" % statistics.mean(L[i] for i in ids))
print("md5", hashlib.md5(open(OUT, "rb").read()).hexdigest())
