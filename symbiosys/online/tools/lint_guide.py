#!/usr/bin/env python3
"""Lint the composer guide: no pool names, no two-condition congestion conjunctions, no application names.
usage: lint_guide.py <guide.md>  -> prints counts and offending lines; exit 1 on any hit."""
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
POOL = re.compile(r"(?<![A-Za-z0-9_/<\"])(S|M|L|Sp|Mp|Lp)(?![A-Za-z0-9_])(?!\s*=\s*\w)")
POOL_PHRASE = re.compile(r"\b(pool|pools|on|to|onto|->)\s+(S|M|L)\b|\b(S|M|L)\s*/\s*(S|M|L)\b|\b(S|M|L)[- ](busy|heavy|hold|normal|slow|idle)\b", re.I)
BAND = r"(busy|slow(?:ed)?|normal|idle|offload|offloading|hold|heavy|>\s*\d|>=\s*\d|<\s*\d|\d(?:\.\d)?x)"
CONJ = re.compile(r"\b(\w+)\s+(?:is\s+|reads\s+)?" + BAND + r"\b[^.\n]*\band\b[^.\n]*\b(\w+)\s+(?:is\s+|reads\s+)?" + BAND, re.I)
BENCH = re.compile(r"\b(bcp|bcb|tp|foqa|hotpotqa|humaneval(?:_pro)?|bigcodebench|travelplanner|financebench|aime)\b", re.I)
hits = {"pool_names": [], "pool_phrases": [], "conjunctions": [], "bench_names": []}
for i, ln in enumerate(txt.splitlines(), 1):
    for m in POOL.finditer(ln):
        hits["pool_names"].append((i, m.group(0), ln.strip()[:120]))
    if POOL_PHRASE.search(ln): hits["pool_phrases"].append((i, ln.strip()[:120]))
    for m in CONJ.finditer(ln):
        a, b = m.group(1).lower(), m.group(3).lower()
        if a != b and a not in ("it", "that", "which", "step", "steps", "class", "classes", "every", "row", "table") and b not in ("it", "that", "which", "step", "steps", "class", "classes", "every", "row", "table"):
            hits["conjunctions"].append((i, m.group(0)[:100]))
    if BENCH.search(ln): hits["bench_names"].append((i, ln.strip()[:120]))
tot = sum(len(v) for v in hits.values())
print(f"LINT {sys.argv[1]}: pool_names={len(hits['pool_names'])} pool_phrases={len(hits['pool_phrases'])} conjunctions={len(hits['conjunctions'])} bench_names={len(hits['bench_names'])} -> {'CLEAN' if tot == 0 else 'FAIL'}")
for k, v in hits.items():
    for h in v: print(f"  {k}: line {h[0]}: {h[1:]}")
sys.exit(1 if tot else 0)
