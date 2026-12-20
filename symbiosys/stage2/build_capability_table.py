#!/usr/bin/env python3
"""Build capability_table.json (per application, step role and served model pool) from learning-time data only: idle
per-step A/B runs on the offline items, and every learning-time task in which a role ran on S or M under a background-load
scenario, compared item by item with the all-L baseline of the same scenario. Uses no evaluation task and no task text.
usage: build_capability_table.py <stage2_runs_dir> <idle_ab_dir> <out_json>  (directory layout as written by stage2/learn.py;
       idle_ab_dir as written by scripts/measure_stage1.sh; an application missing there falls back to experience/<app>/tier_ab.json)"""
import collections, glob, json, os, sys
R, IDLE_AB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = ("bcp", "tp", "bcb", "foqa", "hotpotqa", "humaneval_pro")


def load(d):
    out = {}
    for b in B:
        f = f"{d}/{b}/round.json"
        if os.path.exists(f): out[b] = json.load(open(f))
    return out


base = {"L-heavy": [load(f"{R}/baseline/L-heavy/run1"), load(f"{R}/baseline/L-heavy/run2")], "S-busy": [load(f"{R}/baseline/S-busy/run1")]}


def base_pass(cond, b):
    recs = {}
    for bd in base[cond]:
        for r in bd.get(b, {}).get("records", []): recs.setdefault(r["item"], []).append(r["pass"])
    return {i: sum(v) / len(v) for i, v in recs.items()}


runs = [("L-heavy", "r2 policy s0", f"{R}/r2"), ("L-heavy", "r2 C3", f"{R}/r2/C3_placebo"), ("L-heavy", "r3 policy s1", f"{R}/r3"), ("L-heavy", "r3 C3", f"{R}/r3/C3_placebo"),
        ("L-heavy", "r5 policy s2", f"{R}/r5"), ("L-heavy", "r5 C3", f"{R}/r5/C3_placebo"), ("L-heavy", "C4 hints", f"{R}/oracle/L-heavy/run1"), ("L-heavy", "C2 guide-off", f"{R}/guide_off/L-heavy/run1"),
        ("S-busy", "r4 policy s0", f"{R}/r4"), ("S-busy", "r4 C3", f"{R}/r4/C3_placebo")]
for d in sorted(glob.glob(f"{R}/verify/*/*/run*")):
    cond = d.split("/")[-2]; runs.append((cond, "verify " + d.split("/")[-3] + " " + d.split("/")[-1], d))
tab = collections.defaultdict(lambda: {"n": 0, "kept": 0, "lost": 0, "gain": 0, "solo": 0, "runaway": 0})
for cond, label, d in runs:
    data = load(d)
    for b in B:
        if b not in data: continue
        bp = base_pass(cond, b)
        for r in data[b]["records"]:
            off = sorted({s["step"] for s in r.get("steps", []) if s.get("tier") in ("S", "M") and s.get("step") and not str(s["step"]).startswith("composer") and not s.get("decision")})
            if not off or r["item"] not in bp: continue
            delta = r["pass"] - bp[r["item"]]
            for st in off:
                tier = [s["tier"] for s in r["steps"] if s.get("step") == st and s.get("tier") in ("S", "M")][0]
                k = (b, st, tier, cond); t = tab[k]; t["n"] += 1; t["kept"] += int(delta >= 0); t["lost"] += int(delta < 0); t["gain"] += int(delta > 0); t["solo"] += int(len(off) == 1)
                if any(s.get("step") == st and s.get("finish") == "length" for s in r["steps"]): t["runaway"] += 1
ab = {}
for b in B:
    f = f"{IDLE_AB}/{b}/tier_ab.json"
    if not os.path.exists(f): f = f"{ROOT}/experience/{b}/tier_ab.json"
    if os.path.exists(f):
        j = json.load(open(f))
        for k, c in j["cells"].items():
            if str(c["step"]).startswith("FORM"): continue
            ab[(b, c["step"], c["tier"])] = {"d_pass": c["d_pass"], "flips": c["flips"], "len": c.get("step_len_finish"), "base": j["baseline"]["pass"]}
rows = []
keys = sorted(set([k[:3] for k in tab]) | set(ab))
for (b, st, tier) in keys:
    a = ab.get((b, st, tier)); lh = tab.get((b, st, tier, "L-heavy")); sb = tab.get((b, st, tier, "S-busy"))
    def net20(t): return None if not t or t["n"] == 0 else round((t["gain"] - t["lost"]) * 20 / t["n"], 1)
    idle = a["d_pass"] if a else None
    flag = ""
    for name, t in (("L-heavy", lh), ("S-busy", sb)):
        n20 = net20(t)
        if idle is not None and n20 is not None and abs(n20 - idle) > 2: flag += f" DIFF({name}: {n20:+} vs idle {idle:+})"
    rows.append((b, st, tier, f"{idle:+d}/20 (flips {a['flips']}, len {a['len']})" if a else "—",
                 (f"n {lh['n']} kept {lh['kept']} lost {lh['lost']} gain {lh['gain']} (solo {lh['solo']}, length-hits {lh['runaway']}) net/20 {net20(lh):+}" if lh else "—"),
                 (f"n {sb['n']} kept {sb['kept']} lost {sb['lost']} gain {sb['gain']} net/20 {net20(sb):+}" if sb else "—"), flag or ("stable" if (a and lh) else "one condition only")))
json.dump({"rows": [dict(zip(("bench", "step", "tier", "idle_ab", "L_heavy", "S_busy", "flag"), r)) for r in rows], "tab": {"|".join(k): v for k, v in tab.items()}, "ab": {"|".join(k): v for k, v in ab.items()}}, open(OUT, "w"), indent=1)
print("rows", len(rows), "->", OUT)
