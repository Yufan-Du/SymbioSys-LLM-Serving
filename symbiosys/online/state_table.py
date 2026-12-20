#!/usr/bin/env python3
"""Serving-state table shown to the online composer: one row per model-pool class (small / mid / large; no pool names).
rel_price = live slowdown x idle reference, normalised to the largest class at idle; headroom from in-flight/band;
cap advice from the band. Pure function of (rows, class map, idle references, capability hints)."""
CLASS_ORDER = ("largest", "mid", "small")
NAMES = {"large": "largest", "mid": "mid", "small": "small"}
CAP_ADVICE = {"normal": "none", "consider offloading": "2048", "offload more": "1024", "unknown": "none"}


def class_name(c):
    b, _, suf = c.partition("_"); return NAMES.get(b, b) + (("_" + suf) if suf else "")


def class_rows(rows, classmap, refs):
    """rows (serving_state.build, one per pool) + classmap {class: pool} -> class rows sorted largest, mid, small (base first, _slow after)"""
    byp = {r["pool"]: r for r in rows}; lb = float((refs.get(classmap.get("large", "L")) or refs.get("L") or {}).get("s_per_tok") or 1.0)
    out = []
    for c, pool in classmap.items():
        r = byp.get(pool) or {}; sl = r.get("slowdown_x"); b = float((refs.get(pool) or {}).get("s_per_tok") or lb)
        inf = r.get("in_flight"); band = r.get("band") or "unknown"
        headroom = "high" if (inf is not None and inf <= 2 and band in ("normal", "unknown")) else ("some" if band in ("normal", "consider offloading") else "none")
        out.append({"class": class_name(c), "class_key": c, "pool_hidden": pool, "in_flight": inf, "waiting": r.get("waiting"), "slowdown_x": sl,
                    "rel_price": round((sl if isinstance(sl, (int, float)) else 1.0) * b / lb, 2), "headroom": headroom, "band": band,
                    "prefill_x": r.get("prefill_x"), "long_prompts_60s": r.get("long_prompts_60s"), "cap_advice": CAP_ADVICE.get(band, "none"), "cap_advice_moved_only": CAP_ADVICE.get(band, "none")})
    rank = {"largest": 0, "mid": 1, "small": 2}
    out.sort(key=lambda x: (rank.get(x["class"].split("_")[0], 9), "_slow" in x["class"]))
    return out


def render(crow, step_caps=None, note=True):
    """crow = class_rows(...); step_caps = [(step, template_class, {class: verdict})] -> the <price_table> block (no pool names anywhere)"""
    fields = ["class", "in_flight", "waiting", "rel_price", "headroom", "prefill_x", "long_prompts_60s", "cap_advice_moved_only"]
    fmt = lambda v: "n/a" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
    lines = ["<price_table>"]
    if note: lines.append("# one row per tier class (largest = most capable). rel_price = live slowdown x idle cost relative to the largest class at idle (1.00 = largest class idle); lower is cheaper now. headroom: high = effectively idle, some = loaded, none = saturated. cap_advice_moved_only = a max_tokens suggestion that applies ONLY to a step you move to a smaller class; unmoved steps keep their template cap.")
    lines.append("| " + " | ".join(fields) + " |"); lines.append("|" + "---|" * len(fields))
    for r in crow: lines.append("| " + " | ".join(fmt(r.get(f)) for f in fields) + " |")
    if step_caps:
        lines.append("per-step hints (template class | capability of the smaller classes for THIS step, from the capability table: ok / ok_with_check / no / unknown):")
        for name, tc, caps in step_caps:
            lines.append(f"- {name} | template {class_name(tc)} | " + ", ".join(f"{class_name(c)}: {v}" for c, v in caps.items()))
    lines.append("</price_table>")
    return "\n".join(lines)
