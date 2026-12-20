#!/usr/bin/env python3
"""Stage II learning state: references the frozen Stage I states (by md5) and holds the learned serving experience, each
artefact versioned by md5: the serving-state table specification (markdown with a json block read by serving_state.py),
the interpretation guide, per-application conditional rules, per-step prompt variants for smaller pools, and the composer
pool. The seed is a starting hypothesis; the examiner edits it during learning.
usage: stage2_state.py seed <stage1_frozen_dir> <out.json> | show <state.json>"""
import hashlib, json, os, sys, time
H = os.path.expanduser("~")
BENCHES = ("bcp", "tp", "bcb", "foqa", "hotpotqa", "humaneval_pro")

SEED_SPEC = """# Price table spec — v0 (seed; learned artefact, edited by the examiner)
What the composer sees before every task: one row per pool (S = small MoE, 1 GPU; M = medium dense 27B, 1 GPU; L = large, 2 GPUs).
Fields: in_flight (requests on the pool now, gateway view), waiting (queued at the replica), idle_ms_per_tok (calibrated idle per-output-token
latency), cur_ms_per_tok (current median per-output-token latency over the last window), slowdown_x = cur / idle (1.0 = idle speed),
band (from the guide's thresholds), ttft_est_s (estimated time to first token = request latency minus decode time, median over the window), prefill_tok_s (prompt tokens the pool processed per second over the window), prefill_x (prefill_tok_s / the pool's calibrated prefill capacity: S 50k, M 2k, L 25k tok/s), long_prompts_60s (requests with >= 8k prompt tokens in the window). A pool can show a low in-flight count yet be prefill-bound.
How computed: gateway control API /status signals (median s per output token of gateway-routed requests over 60 s) first; the gateway
request log tail when /status has < 3 samples; an in-flight model (slowdown ~ 1 + slope x in-flight, slopes from the prelim-2 calibration)
when neither has samples. Never any task information.
```json
{"fields": ["pool", "model", "in_flight", "waiting", "idle_ms_per_tok", "cur_ms_per_tok", "slowdown_x", "band", "ttft_est_s", "prefill_tok_s", "prefill_x", "long_prompts_60s"],
 "format": "table", "slowdown_source": ["gateway_lat_ratio", "request_log", "inflight_model"], "window_s": 60, "decimals": 2,
 "inflight_slope": {"S": 0.031, "M": 0.15, "L": 0.037},
 "bands": [[0.0, 1.5, "normal"], [1.5, 2.0, "consider offloading"], [2.0, 1e9, "offload more"]],
 "presentation": "raw", "verbosity": "verbose", "idle_column": true, "order": "table_first",
 "note": "slowdown_x = current per-output-token latency / idle reference of the same pool (1.0 = idle); prefill_x = recent prompt-token throughput / the pool's prefill capacity"}
```
Presentation (a learned choice, STAGE2_DESIGN §7): presentation raw | bands | ranked | step_hints; verbosity terse | verbose; idle_column; order table_first | guide_first.
"""

SEED_GUIDE = """# Interpretation guide — v0 (seed = human-specified bands stated as the STARTING HYPOTHESIS; every statement below is to be confirmed, refined or
# deleted by the examiner from measured evidence. Nothing here is item-specific.)
## Reading the table
- slowdown_x is the pool's current per-output-token latency relative to its idle speed; in_flight/waiting say how crowded it is; ttft_est_s is the
  expected wait before the first token. A pool at 1.0x serves at idle speed whatever the other pools do.
## Bands (hypothesis)
- 1.0–1.5x: NORMAL — keep the template's tiers and steps.
- 1.5–2.0x: CONSIDER OFFLOADING — move steps that are short, well-specified or verifiable (query writing, digesting, formatting, review) to a pool that
  is in the normal band; keep the main reasoning step where it is.
- > 2.0x: OFFLOAD MORE — also consider the main step if the receiving pool is in the normal band; add verification (review on) when a step leaves L;
  use the detailed prompt variant for S/M; drop or merge steps that are redundant under load (a second gather round, an ensemble sample).
## What not to offload (hypothesis)
- The final answer / plan step of long-context tasks (travel plan, long-document QA) stays on L unless L is > 2.0x AND the receiving pool is normal.
- Steps whose A/B table shows a loss of >= 2 items of 20 on the smaller tier are not moved without a review step.
## Prefill (human seed, from the Stage I per-step A/B runs): slowdown_x is per OUTPUT token and includes prefill; a step with a long prompt (> 8k tokens) pays prefill on the
  receiving pool (M ~1-2k tokens/s -> 20-40 s for 40k tokens): raw-context steps (gather/digest/decompose/answer over retrieved text) are NOT moved to S/M; move the
  steps that read a digest or a short input.
## When more than one pool is slowed (never observed during learning; human seed): rank pools by slowdown_x; if every pool is > 2x keep the template's tiers (L).
## Pool characteristics (measured, 2026-10-15)
- M tolerates many concurrent SHORT requests (64 short requests in flight -> 2.4x) but a few LONG-context ones saturate it (its prefill capacity is ~2k prompt tokens/s): S/M offloads should carry SHORT contexts — digest first, then hand the digest (not the raw gathered text) to the smaller model; watch prefill_x and long_prompts_60s, not only in_flight.
## How to offload
- Delegating to S/M: use the detailed prompt variant, cap the output (max_tokens), and turn review on if it is off.
- The reverse: when S or M is the slowed pool, do not move steps there; move S/M steps back to L if L is normal.
## Evidence log (filled by the examiner: counts of kept / lost quality per step x tier x band)
(none yet)
"""


import re as _re
TABLE_TOKEN = _re.compile(r"normal|consider offloading|offload more|slowdown|in[_ ]flight|prefill|band|waiting|\b\d+(?:\.\d+)?\s*x\b|\b[SML]\b[^.]{0,40}\b(slow|busy|loaded|idle|congest)", _re.I)


DEST_POOL = _re.compile(r"\b(on|to|onto|->|→)\s+[SML]\b")
TWO_POOL_BANDS = _re.compile(r"\b[SML]\b[^.;]{0,40}\b(slowdown|band|<|>|≥|≤|x)\b[^.;]{0,60}\band\b[^.;]{0,40}\b[SML]\b[^.;]{0,40}\b(slowdown|band|<|>|≥|≤|x)\b", _re.I)
LINT_V2 = os.environ.get("SYMBIOSYS_S2_LINT_V2", "1") == "1"


def lint_rules(txt):
    """SANITY_1540 §1.2: a conditional rule must reference the TABLE (a band name, slowdown/in-flight/prefill/waiting, an 'N x' figure, or a pool described
    as slow/busy/loaded/idle); task-only rules (= static tiers by the back door) are dropped. -> (kept_text, dropped_lines)"""
    kept, dropped = [], []
    for ln in (txt or "").splitlines():
        if not ln.strip(): continue
        okv2 = (not LINT_V2) or (not DEST_POOL.search(ln) and not TWO_POOL_BANDS.search(ln))
        (kept if (TABLE_TOKEN.search(ln) and okv2) else dropped).append(ln.rstrip())
    out = []; n = 0
    for ln in kept:
        n += 1; out.append(f"{n}. " + _re.sub(r"^\s*\d+[\.\)]\s*", "", ln))
    return "\n".join(out), dropped


def md5s(s):
    return hashlib.md5((s or "").encode()).hexdigest()


def art(text):
    return {"text": text, "md5": md5s(text), "chars": len(text or "")}


def seed_state(stage1_dir, out):
    st = {"version": "s2_v0", "tag": "s0", "parent": None, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "stage1_states": {}, "composer_tier": "S", "composer_max_tokens": 1024,
          "artefacts": {"price_table_spec": art(SEED_SPEC), "interpretation_guide": art(SEED_GUIDE),
                        "rules": {b: "" for b in BENCHES}, "prompt_variants": {b: {} for b in BENCHES}},
          "seed_disclosure": "price_table_spec v0 and interpretation_guide v0 are human-written seeds (human-specified bands 1.0-1.5 / 1.5-2.0 / >2.0 as the starting hypothesis); rules and prompt variants start EMPTY",
          "history": []}
    for b in BENCHES:
        p = f"{stage1_dir}/{b}/stage1.json"
        st["stage1_states"][b] = {"path": p, "md5": hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None}
    json.dump(st, open(out, "w"), indent=1); return st


def apply_edits(state, edits, tag, evidence=None):
    """examiner output -> new state (new md5s); unknown keys ignored; the Stage I states are never touched"""
    new = json.loads(json.dumps(state)); new["parent"] = state.get("tag"); new["tag"] = tag; new["version"] = f"s2_{tag}"
    A = new["artefacts"]; changed = []
    if isinstance(edits.get("price_table_spec_md"), str) and edits["price_table_spec_md"].strip():
        A["price_table_spec"] = art(edits["price_table_spec_md"][:12000]); changed.append("price_table_spec")
    if isinstance(edits.get("interpretation_guide_md"), str) and edits["interpretation_guide_md"].strip():
        A["interpretation_guide"] = art(edits["interpretation_guide_md"][:12000]); changed.append("interpretation_guide")
    for b, txt in (edits.get("rules") or {}).items():
        if b in BENCHES and isinstance(txt, str):
            kept, dropped = lint_rules(txt)
            A["rules"][b] = kept[:4000]; changed.append(f"rules.{b}" + (f" (dropped {len(dropped)} task-only rule(s))" if dropped else ""))
            new.setdefault("rule_lint", {})[b] = {"kept": kept.count("\n") + (1 if kept.strip() else 0), "dropped": dropped}
    for b, d in (edits.get("prompt_variants") or {}).items():
        if b in BENCHES and isinstance(d, dict):
            for s, txt in d.items():
                if isinstance(txt, str):
                    if txt.strip():
                        A["prompt_variants"][b][s] = txt[:8000]
                    else:
                        A["prompt_variants"][b].pop(s, None)
                    changed.append(f"variant.{b}.{s}")
    ct = str(edits.get("composer_tier", "")).upper()[:1]
    if ct in ("S", "M"):
        new["composer_tier"] = ct; changed.append("composer_tier")
    new["history"] = (state.get("history") or []) + [{"tag": tag, "parent": state.get("tag"), "changed": changed, "evidence": evidence, "summary": str(edits.get("change_summary", ""))[:600],
                                                      "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}]
    return new, changed


def state_md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        st = seed_state(sys.argv[2], sys.argv[3]); print(json.dumps({"tag": st["tag"], "artefacts": {k: (v["md5"] if isinstance(v, dict) and "md5" in v else "...") for k, v in st["artefacts"].items()}, "stage1": {b: (v["md5"] or "MISSING")[:8] for b, v in st["stage1_states"].items()}}))
    elif sys.argv[1] == "show":
        st = json.load(open(sys.argv[2])); print(json.dumps({k: v for k, v in st.items() if k != "artefacts"}, indent=1)); print(st["artefacts"]["interpretation_guide"]["text"])
