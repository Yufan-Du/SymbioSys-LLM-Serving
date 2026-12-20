#!/usr/bin/env python3
"""Per-step model-pool choice in code: candidates are the pool classes on which the step's role is capable (or capable with a
check when the plan carries a verification step) plus the template class; each candidate is priced with its own computation
(prompt variant, output cap, learning-time token medians) under the live slowdown of its pool, and the cheapest is chosen.
Also loads the class map (class -> pool) and the pool list."""
import json, os

CLASSES = ("small", "mid", "large")
DEFAULT_CLASSMAP = {"small": "S", "mid": "M", "large": "L"}
BAND_RANK = {"normal": 0, "consider offloading": 1, "offload more": 2}
CAP_MIN, CAP_MAX = 256, 32768
DEFAULTS = {"margin": 0.10, "qweight": 0.0, "cap_band": "consider offloading", "prefill": False, "ok_with_check": "require"}
PREFILL_TOK_S = {"S": 50000.0, "M": 2000.0, "L": 25000.0}


def load_json(path):
    return json.load(open(path))


def pools_env():
    """deployment pool set (k-linear): SYMBIOSYS_POOLS comma list, default S,M,L; virtual pools (Sp/Mp/Lp) are slowed shims of their base pool"""
    v = os.environ.get("SYMBIOSYS_POOLS", "S,M,L")
    return tuple(x.strip() for x in v.split(",") if x.strip())


def base_class(c):
    """annotation lookups for a derived class (e.g. small_slow) use its base class (small)"""
    return c.split("_", 1)[0]


def load_classmap(pools=None):
    v = os.environ.get("SYMBIOSYS_POOL_CLASSMAP"); pools = set(pools or pools_env())
    if not v: m = dict(DEFAULT_CLASSMAP)
    else: m = json.load(open(v)) if os.path.exists(v) else json.loads(v)
    assert set(CLASSES) <= set(m), ("classmap must contain the three base classes", m)
    assert all(base_class(c) in CLASSES for c in m), ("derived class names must be <base>_<suffix>", m)
    assert set(m.values()) <= pools, ("classmap pools not in SYMBIOSYS_POOLS", m, pools)
    assert len(set(m.values())) == len(m), ("classmap must be one-to-one", m)
    return m


def base_latency(refs, pool, in_tok, out_tok, prefill=False):
    r = refs.get(pool) or {}
    a = float(r.get("ttft_s") or 0.0); b = float(r.get("s_per_tok") or 0.0)
    pf = (float(in_tok) / PREFILL_TOK_S.get(pool, 25000.0)) if prefill else 0.0
    return a + pf + b * float(out_tok)


def price(refs, pool, in_tok, out_tok, slowdown, own_inflight, prefill=False):
    base = base_latency(refs, pool, in_tok, out_tok, prefill)
    sl = float(slowdown) if isinstance(slowdown, (int, float)) and slowdown > 0 else 1.0
    own = float(own_inflight) if isinstance(own_inflight, (int, float)) and own_inflight > 0 else 0.0
    return base * sl + own * base, base, sl, own


def choose_step(ann, refs, classmap, snapshot, own_inflight, has_check, margin=None, qweight=None, cap_band=None, prefill=None, ok_with_check=None):
    """-> decision record for one step. ann = annotation entry (template_class, movable, capable{class}, tokens{class}{in,out}, move_cap{class}, slow_cap{band})"""
    margin = DEFAULTS["margin"] if margin is None else margin; qweight = DEFAULTS["qweight"] if qweight is None else qweight
    cap_band = DEFAULTS["cap_band"] if cap_band is None else cap_band; prefill = DEFAULTS["prefill"] if prefill is None else prefill
    owc = DEFAULTS["ok_with_check"] if ok_with_check is None else ok_with_check
    sl = (snapshot or {}).get("slowdown") or {}; bd = (snapshot or {}).get("band") or {}; own_inflight = own_inflight or {}
    tc = ann["template_class"]; cands = []
    for c in classmap:
        b = base_class(c); pool = classmap[c]
        cap_v = "template" if c == tc else ("template_slow" if b == tc else (ann.get("capable") or {}).get(b, "unknown"))
        allowed = (c == tc) or (b == tc) or (ann.get("movable") and (cap_v == "ok" or (cap_v == "ok_with_check" and (has_check or owc == "allow"))))
        tok = (ann.get("tokens") or {}).get(b) or (ann.get("tokens") or {}).get(tc) or {"in": 1000, "out": 512}
        cap = None if b == tc else ((ann.get("move_cap") or {}).get(b))
        out = min(int(tok["out"]), int(cap)) if cap else int(tok["out"])
        pred, base, sl_used, own = price(refs, pool, int(tok["in"]), out, sl.get(pool), own_inflight.get(pool), prefill)
        w = qweight if cap_v == "ok_with_check" else 0.0
        cands.append({"class": c, "pool": pool, "capable": cap_v, "allowed": bool(allowed), "in": int(tok["in"]), "out": out, "move_cap": cap, "slowdown": sl_used,
                      "slowdown_raw": sl.get(pool), "band": bd.get(pool), "own_inflight": own, "base": round(base, 3), "pred": round(pred, 3), "score": round(pred * (1 + w), 3)})
    tmpl = next(x for x in cands if x["class"] == tc); others = [x for x in cands if x["allowed"] and x["class"] != tc]
    best = min(others, key=lambda x: x["score"]) if others else None
    if best and best["score"] <= (1.0 - margin) * tmpl["score"]:
        chosen, reason = best, "saving>=margin"
    else:
        chosen, reason = tmpl, ("no_candidate" if not others else "saving<margin")
    band = chosen["band"]; cap_regime = None
    if band in BAND_RANK and BAND_RANK[band] >= BAND_RANK.get(cap_band, 1):
        sc = ann.get("slow_cap") or {}
        cap_regime = sc.get(band) or (sc.get("offload more") if BAND_RANK[band] >= 2 else None)
    caps = [x for x in (chosen["move_cap"], cap_regime) if x]
    cap_raw = min(caps) if caps else None
    cap_final = max(CAP_MIN, min(CAP_MAX, int(cap_raw))) if cap_raw else None
    return {"template_class": tc, "chosen_class": chosen["class"], "chosen_pool": chosen["pool"], "moved": chosen["class"] != tc, "reason": reason,
            "has_check": bool(has_check), "cap": cap_final, "cap_raw": cap_raw, "cap_regime": cap_regime, "variant": bool(ann.get("variant")) and base_class(chosen["class"]) != tc,
            "margin": margin, "qweight": qweight, "cap_band": cap_band, "prefill": prefill, "ok_with_check": owc, "candidates": cands}


if __name__ == "__main__":
    import sys
    ann = json.load(open(sys.argv[1]))["annotation"]; refs = json.load(open(sys.argv[2])); os.environ["SYMBIOSYS_POOLS"] = "S,M,L,Sp,Mp,Lp"; os.environ["SYMBIOSYS_POOL_CLASSMAP"] = sys.argv[3]
    cm = load_classmap(); print("classmap", cm)
    for pool in ("Sp", "Mp", "Lp"): refs.setdefault(pool, {"s_per_tok": refs[pool[0]]["s_per_tok"] * {"Sp": 2.0, "Mp": 1.3, "Lp": 1.5}[pool], "ttft_s": refs[pool[0]]["ttft_s"]})
    tests = [("hotpotqa", "answer", {"S": 1.0, "M": 1.0, "L": 1.0, "Sp": 1.0, "Mp": 1.0, "Lp": 1.0}, False, "S"),
             ("hotpotqa", "answer", {"S": 4.0, "M": 1.0, "L": 1.0, "Sp": 1.0, "Mp": 1.0, "Lp": 1.0}, False, "Sp"),
             ("humaneval_pro", "generate", {"S": 1.0, "M": 1.0, "L": 3.0, "Sp": 1.0, "Mp": 1.0, "Lp": 1.0}, True, "M"),
             ("humaneval_pro", "generate", {"S": 1.0, "M": 3.0, "L": 3.0, "Sp": 1.0, "Mp": 1.0, "Lp": 1.0}, True, "Mp"),
             ("humaneval_pro", "generate", {"S": 1.0, "M": 3.0, "L": 3.0, "Sp": 1.0, "Mp": 3.0, "Lp": 1.0}, True, "Lp"),
             ("bcb", "generate", {"S": 1.0, "M": 1.0, "L": 5.0, "Sp": 1.0, "Mp": 1.0, "Lp": 1.0}, True, "Lp"),
             ("bcp", "answer", {"S": 1.0, "M": 1.0, "L": 2.5, "Sp": 1.0, "Mp": 1.0, "Lp": 1.0}, False, "Lp")]
    bad = 0
    for bench, step, sl, chk, want in tests:
        bands = {p: ("offload more" if v > 2 else "consider offloading" if v >= 1.5 else "normal") for p, v in sl.items()}
        d = choose_step(ann[bench][step], refs, cm, {"slowdown": sl, "band": bands}, {}, chk)
        ok = d["chosen_pool"] == want; bad += (not ok)
        print(("PASS" if ok else "FAIL"), bench, step, "check", chk, "sl", sl, "->", d["chosen_pool"], d["reason"], "cap", d["cap"], "variant", d["variant"], "| preds", {c["pool"]: (c["pred"], c["allowed"]) for c in d["candidates"]}, "(want", want + ")")
    print("UNIT_K6", "PASS" if not bad else f"FAIL {bad}"); sys.exit(1 if bad else 0)
