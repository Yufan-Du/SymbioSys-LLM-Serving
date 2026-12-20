#!/usr/bin/env python3
"""Arrival files for the end-to-end serving test (one mixed test over the six applications, ids + times only).
  medium : every evaluation item once (bench/splits/eval/<app>.txt, 100 per app) = 600 requests over a 300 s window (lambda 2.0)
  light  : per app the FIRST k = 50 items in the medium arrival order = 300 requests (lambda 1.0)
  heavy  : all 600 medium items + the same 50-per-app prefix once more as repeat requests (repeat = 1, distinct idx) = 900 (lambda 3.0)
Times = sorted i.i.d. U[0, window] (Poisson arrivals conditioned on n; lambda = n / window). sha1 = sha1(json.dumps(arrivals, sort_keys=True)).
  derive : light / heavy from a medium file, exactly as for the paper files: request sequence = random.Random(f"v11|{seed}|seq|{kind}|{n}")
           shuffle of the entry list (within-app item order = medium order), times from random.Random(f"v11|{seed}|times|{kind}|{n}").
           `derive --source arrivals_medium_600.json --level light --seed 9` reproduces arrivals_light_300.json (sha1 96e5998f805a...);
           --level heavy reproduces arrivals_heavy_900.json (5a7ce5be51f7...).
  medium : a NEW medium file from the evaluation splits with a seeded per-app order, a seeded uniform app sequence and sorted U[0, window]
           times. The paper's medium file (arrivals_medium_600.json, seed 9) was built from the same 600 items with an older generator
           whose item-selection bookkeeping is not part of this repository; use the shipped file to reproduce the paper.
usage: make_arrivals.py derive --source arrivals_medium_600.json --level light|heavy --out <path> [--k 50] [--seed 9] [--window 300]
       make_arrivals.py medium --seed <s> --out <path> [--splits bench/splits/eval] [--window 300]"""
import argparse, collections, hashlib, json, os, random
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APPS = ["bcb", "bcp", "foqa", "hotpotqa", "humaneval_pro", "tp"]

def sha1(A): return hashlib.sha1(json.dumps(A, sort_keys=True).encode()).hexdigest()

def times(rt, n, win):
    ts = sorted(rt.uniform(0, win) for _ in range(n))   # ONE generator for all draws
    assert len(set(ts)) == n and ts[0] < 10 and ts[-1] > win - 10, ("times not spread over the window", ts[0], ts[-1])
    return ts

def finish(level, A, win, seed, extra):
    cnt = collections.Counter(x["bench"] for x in A)
    return {"level": level, "split": "eval", "lambda": round(len(A) / win, 4), "window": win, "seed": seed, "n_total": len(A),
            "per_bench": dict(cnt), "benches": sorted(cnt), "sha1": sha1(A), **extra, "arrivals": A}

def derive(a):
    S = json.load(open(a.source)); order = collections.defaultdict(list)
    for x in S["arrivals"]: order[x["bench"]].append(x["case_id"])          # medium arrival order per app
    B = sorted(order); prefix = {b: order[b][:a.k] for b in B}
    if a.level == "light": kind = "bench_prefix"; entries = [(b, c, 0) for b in B for c in prefix[b]]
    else: kind = "repeat_prefix"; entries = [(b, c, 0) for b in B for c in order[b]] + [(b, c, 1) for b in B for c in prefix[b]]
    n = len(entries)
    random.Random(f"v11|{a.seed}|seq|{kind}|{n}").shuffle(entries)
    ts = times(random.Random(f"v11|{a.seed}|times|{kind}|{n}"), n, a.window)
    A = [{"t": round(t, 3), "bench": b, "case_id": c, "idx": i, "repeat": r} for i, ((b, c, r), t) in enumerate(zip(entries, ts))]
    return finish(a.level, A, a.window, a.seed, {"derivation": {"from": os.path.basename(a.source), "source_content_sha1": S["sha1"], "kind": kind, "k": a.k,
                  "repeats": sum(x["repeat"] for x in A), "unique_items": len({(x["bench"], x["case_id"]) for x in A})}})

def medium(a):
    items = {b: [l.strip() for l in open(os.path.join(a.splits, f"{b}.txt")) if l.strip()] for b in APPS}
    for b in APPS: random.Random(f"medium|{a.seed}|order|{b}").shuffle(items[b])
    seq = [b for b in APPS for _ in items[b]]; random.Random(f"medium|{a.seed}|seq").shuffle(seq)
    it = {b: iter(items[b]) for b in APPS}; n = len(seq)
    ts = times(random.Random(f"medium|{a.seed}|times|{n}"), n, a.window)
    A = [{"t": round(t, 3), "bench": b, "case_id": next(it[b]), "idx": i} for i, (b, t) in enumerate(zip(seq, ts))]
    return finish("medium", A, a.window, a.seed, {"derivation": {"kind": "all_eval_items", "splits": os.path.relpath(a.splits, ROOT)}})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("derive"); d.add_argument("--source", required=True); d.add_argument("--level", required=True, choices=["light", "heavy"])
    d.add_argument("--k", type=int, default=50); d.add_argument("--seed", type=int, default=9); d.add_argument("--window", type=float, default=300.0); d.add_argument("--out", required=True)
    m = sp.add_parser("medium"); m.add_argument("--seed", type=int, required=True); m.add_argument("--splits", default=os.path.join(ROOT, "bench", "splits", "eval"))
    m.add_argument("--window", type=float, default=300.0); m.add_argument("--out", required=True)
    a = ap.parse_args(); out = derive(a) if a.cmd == "derive" else medium(a)
    json.dump(out, open(a.out, "w"), indent=1)
    print(os.path.basename(a.out), "n", out["n_total"], out["per_bench"], "lambda", out["lambda"], "sha1", out["sha1"][:12])
