#!/usr/bin/env python3
"""Stage II examiner: builds the examiner prompt (examiner_prompt.md) from one measured round and the baseline of the same
serving scenario, calls the teacher model, parses and validates the proposed edits to the capability knowledge and guidelines
(leakage gate: no item text, no task ids) and returns them for stage2_state.apply_edits.
Also usable offline on existing round directories: examiner.py prompt <round_dir> <baseline_dir> <state.json>"""
import json, os, re, sys, time, urllib.request
S2DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, S2DIR)
import stage2_common as C
H = os.path.expanduser("~")
TEACHER_URL = os.environ.get("SYMBIOSYS_TEACHER_URL", "http://127.0.0.1:8340") + "/job/stage2/v1/chat/completions"
SYS_TEACHER = "You are an expert in LLM agent workflow optimisation and serving systems. You write precise, general, bench-level guides and rules from measured evidence."
PROMPT = open(os.path.join(S2DIR, "examiner_prompt.md")).read()
BANDS = [(0, 1.5, "normal"), (1.5, 2.0, "consider"), (2.0, 1e9, "offload")]


def band(x):
    if x is None: return "unknown"
    for lo, hi, n in BANDS:
        if lo <= x < hi: return n
    return "offload"


def tid(bench, items, iid):
    return f"{bench[:3].upper()}-T{items.index(iid) + 1:02d}" if iid in items else f"{bench[:3].upper()}-T??"


def load_round(d):
    """round dir -> {bench: {"summary", "records"}} from <d>/<bench>/round.json"""
    out = {}
    for b in C.BENCHES:
        f = f"{d}/{b}/round.json"
        if os.path.exists(f):
            out[b] = json.load(open(f))
    return out


def served_tier_of(step_rec):
    return step_rec.get("tier") or ("L" if (step_rec.get("served") or "L").upper().startswith("L") else step_rec.get("served"))


def evidence(round_data, base_data, state):
    cases, agg, kept, lost, redundant, stay_l, runaway = [], {}, [], [], [], [], []
    for b in C.BENCHES:
        R = round_data.get(b); B = base_data.get(b)
        if not R: continue
        items = C.items(b); brec = {r["item"]: r for r in (B or {}).get("records", [])}
        for r in R["records"]:
            bo = brec.get(r["item"]); t = tid(b, items, r["item"])
            lines = [f"{b} {t} outcome {r['pass']}/{r.get('score')} baseline {(bo or {}).get('pass', '?')}/{(bo or {}).get('score', '?')} JCT {r.get('wall')} s (baseline {(bo or {}).get('wall', '?')})"
                     + (f" RUNAWAY on S/M: {r.get('runaway')} (answer {r.get('answer_chars')} chars{'; answer exceeded the judge context -> counted as fail' if r.get('score_error') else ''})" if r.get("runaway") else "")]
            if r.get("runaway"): runaway.append(f"{t}:{'+'.join(str(x) for x in r['runaway'])}")
            disp = {(s.get("step")): s for s in (r.get("dispatch") or [])}
            off = []; onl = []
            for s in r.get("steps") or []:
                st = s.get("step") or "?"; tier = served_tier_of(s) or "?"; dp = disp.get(st) or {}
                if str(st).startswith("composer"):
                    if st == "composer": lines.append(f"  composer       {tier} (decision call; not a flow step) lat {s.get('lat_s')} s")
                    continue
                sl = dp.get("slowdown_at_dispatch") or r.get("slowdown_at_start") or {}
                slp = sl.get(tier) if isinstance(sl, dict) else None
                lines.append(f"  {st:14s} {tier} slowdown S/M/L {sl.get('S') if isinstance(sl, dict) else '?'}/{sl.get('M') if isinstance(sl, dict) else '?'}/{sl.get('L') if isinstance(sl, dict) else '?'} in {s.get('in')} out {s.get('out')} lat {s.get('lat_s')} s {s.get('finish')}")
                k = (b, st, tier, band(slp)); a = agg.setdefault(k, {"n": 0, "pass": 0, "lat": 0.0, "out": 0})
                a["n"] += 1; a["pass"] += r["pass"]; a["lat"] += float(s.get("lat_s") or 0); a["out"] += int(s.get("out") or 0)
                if tier in ("S", "M") and st != "composer": off.append(st)
                if tier == "L" and (slp or 0) >= 1.5: onl.append(st)
            dec = r.get("decisions") or {}
            lines.append(f"  decisions: tiers {json.dumps(dec.get('tiers'))} caps {json.dumps(dec.get('caps'))} variants {json.dumps(dec.get('variants'))} params {json.dumps(r.get('params'))} band_used {dec.get('band_used')!r}")
            cases.append("\n".join(lines))
            if off and bo is not None:
                (kept if r["pass"] == bo["pass"] else (lost if (bo["pass"] and not r["pass"]) else kept)).append(f"{t}:{'+'.join(sorted(set(off)))}")
            if bo is not None and r["pass"] == bo["pass"]:
                pb = bo.get("params") or {}; pr = r.get("params") or {}
                dropped = [k for k, v in pr.items() if k in pb and ((pb[k] in (True,) and v in (False,)) or (isinstance(pb[k], int) and not isinstance(pb[k], bool) and isinstance(v, int) and v < pb[k]))]
                if dropped: redundant.append(f"{t}:{'+'.join(dropped)}")
            if onl and r["pass"] and not off: stay_l.append(f"{t}:{'+'.join(sorted(set(onl)))}")
    agg_lines = [f"| {b} | {st} | {tier} | {bd} | {a['n']} | {a['pass'] / a['n']:.2f} | {a['lat'] / a['n']:.1f} | {a['out'] / a['n']:.0f} |" for (b, st, tier, bd), a in sorted(agg.items())]
    byb = {}
    for ln in cases: byb.setdefault(ln.split(" ", 1)[0], []).append(ln)
    ordered = []; i = 0
    while any(len(v) > i for v in byb.values()):
        for b in C.BENCHES:
            if len(byb.get(b, [])) > i: ordered.append(byb[b][i])
        i += 1
    cases = ordered
    return cases, ["| bench | step | tier | band | n | pass rate | mean lat s | mean out tok |", "|---|---|---|---|---|---|---|---|"] + agg_lines, kept, lost, redundant, stay_l, runaway


def table(round_data, base_data=None):
    L = ["| bench | pass/20 | score | mean JCT s | p90 | tier calls S/M/L | errors |" + (" vs base q | vs base JCT |" if base_data else ""), "|---|---|---|---|---|---|---|" + ("---|---|" if base_data else "")]
    for b in C.BENCHES:
        R = round_data.get(b)
        if not R: continue
        s = R["summary"]; row = f"| {b} | {s['pass']} | {s['score']} | {s['mean_wall']} | {s['p90_wall']} | {s['tier_calls'].get('S', 0)}/{s['tier_calls'].get('M', 0)}/{s['tier_calls'].get('L', 0)} | {s['errors']} |"
        if base_data and base_data.get(b):
            bs = base_data[b]["summary"]; key = "pass" if C.BINARY[b] else "score"
            row += f" {s[key] - bs[key]:+.2f} | {s['mean_wall'] - bs['mean_wall']:+.1f} s ({s['mean_wall'] / max(bs['mean_wall'], 0.01):.2f}x) |"
        L.append(row)
    return "\n".join(L)


def ab_tables(paths):
    out = []
    for p in paths or []:
        if os.path.exists(p):
            try:
                out.append(os.path.basename(os.path.dirname(p)) + ":\n" + "\n".join(open(p).read().splitlines()[:30]))
            except Exception:
                pass
    return "\n".join(out) or "(none)"


def decision_log(round_data, placebo_data, uptake_obj, limit=40):
    """excerpts: tasks where live and placebo plans differ + load-blind tasks: table at start -> decisions -> outcome (no task content)"""
    import uptake as U
    out = []
    for b in C.BENCHES:
        P = round_data.get(b); Pl = (placebo_data or {}).get(b)
        if not P: continue
        items = C.items(b); pl = {r["item"]: r for r in (Pl or {}).get("records", [])}
        for r in P["records"]:
            d = r.get("decisions") or {}; cf = d.get("cf_plan") or {}
            changed = bool(cf) and U.exec_sig(b, r.get("params"), d.get("tiers"), d.get("caps"), d.get("variants")) != U.exec_sig(b, cf.get("params"), cf.get("tiers"), cf.get("caps"), cf.get("variants"))
            blind = bool(U.compliance(b, r, {}).get("blind"))
            if not (changed or blind): continue
            c = pl.get(r["item"])
            cf = d.get("cf_plan") or {}
            out.append(f"{b} {tid(b, items, r['item'])} bands {json.dumps(r.get('band_at_start'))} slowdown {json.dumps(r.get('slowdown_at_start'))} composer {d.get('composer_tier')} -> tiers {json.dumps(d.get('tiers'))} caps {json.dumps(d.get('caps'))} params {json.dumps({k: v for k, v in (r.get('params') or {}).items() if k != 'reason'})} band_used {d.get('band_used')!r} reason_cv {str(d.get('reason_cv'))[:120]!r} | counterfactual(idle table) tiers {json.dumps(cf.get('tiers'))} params-diff {json.dumps([k for k in (cf.get('params') or {}) if (cf.get('params') or {}).get(k) != (r.get('params') or {}).get(k)])} -> {r['pass']}/{r.get('score')} JCT {r.get('wall')}"
                       + (f" | placebo: tiers {json.dumps((c.get('decisions') or {}).get('tiers'))} -> {c['pass']}/{c.get('score')} JCT {c.get('wall')}" if c else "") + (" | LOAD-BLIND (plan == idle-table plan while a > 2x pool served a step)" if blind else ""))
            if len(out) >= limit: return "\n".join(out)
    return "\n".join(out) or "(no changed or load-blind tasks)"


def controls_table(controls):
    if not controls: return "no controls this round"
    L = []
    for name, data in controls.items():
        if not data: L.append(f"{name}: not run"); continue
        L.append(f"{name}: " + "; ".join(f"{b} q {data[b]['summary']['pass' if C.BINARY[b] else 'score']} JCT {data[b]['summary']['mean_wall']}" for b in C.BENCHES if b in data))
    return "\n".join(L)


def build_prompt(state, round_data, base_data, meta, controls=None, uptake_obj=None):
    import uptake as U
    cases, agg, kept, lost, redundant, stay_l, runaway = evidence(round_data, base_data, state)
    A = state["artefacts"]; infeasible = []
    for b in C.BENCHES:
        if b in round_data and b in base_data:
            ok, key, cv, bv = C.quality_ok(round_data[b]["summary"], base_data[b]["summary"], b)
            if not ok: infeasible.append(f"{b} ({key} {cv} vs baseline {bv}: {cv - bv:+.1f} items, single run)")
    spec = json.loads(json.dumps(__import__("price_table").load_spec(A["price_table_spec"]["text"])))
    cases_block = ""; n_in = 0
    for ln in cases:
        if len(cases_block) + len(ln) > 160000: break
        cases_block += ln + "\n"; n_in += 1
    truncated = len(cases) - n_in
    shape = meta.get("bg_shape") or meta.get("bg_pool")
    cond_txt = f"{meta.get('condition')}" + (f" (background shape {shape}: {'PREFILL-heavy synthetic prompts ~4000 words / 256 out' if str(shape).endswith('_pf') else 'DECODE-heavy synthetic prompts ~600 words / 1024 out'})" if meta.get("bg_pool") == "M" else "")
    return PROMPT.format(condition=cond_txt, bg_pool=meta.get("bg_pool"), bg_target=meta.get("bg_target"), bg_measured=meta.get("bg_measured"), n_items=20, conc=meta.get("conc"),
                         elastic_ok=meta.get("elastic_ok"), baseline_table=table(base_data), round_table=table(round_data, base_data), infeasible=", ".join(infeasible) or "none",
                         cases=cases_block, aggregates="\n".join(agg), kept=", ".join(kept) or "none", lost=", ".join(lost) or "none", redundant=", ".join(redundant) or "none",
                         stay_l=", ".join(stay_l) or "none", runaway=", ".join(runaway) or "none", ab_tables=ab_tables(meta.get("ab_paths")), spec_md5=A["price_table_spec"]["md5"][:8], spec=A["price_table_spec"]["text"],
                         guide_md5=A["interpretation_guide"]["md5"][:8], guide=A["interpretation_guide"]["text"], rules=json.dumps(A["rules"], indent=1), variants=json.dumps(A["prompt_variants"], indent=1),
                         uptake=U.render(uptake_obj), controls=controls_table(controls), presentation=json.dumps({k: spec.get(k) for k in ("presentation", "verbosity", "idle_column", "order")}),
                         decision_log=decision_log(round_data, (controls or {}).get("C3_placebo"), uptake_obj)), \
        {"kept": len(kept), "lost": len(lost), "redundant": len(redundant), "stay_l": len(stay_l), "runaway": len(runaway), "cases_shown": n_in, "cases_truncated": truncated, "infeasible": infeasible, "uptake": {k: uptake_obj.get(k) for k in ("U1", "U1_noise", "U1_excess", "U0", "U2", "U3", "U4")} if uptake_obj else None}


def teacher(prompt, tag, runs, max_tokens=60000):
    body = {"model": "opus", "messages": [{"role": "system", "content": SYS_TEACHER}, {"role": "user", "content": prompt}], "max_tokens": max_tokens}
    t_start = time.time(); delay = 15; attempt = 0
    while True:
        attempt += 1
        try:
            req = urllib.request.Request(TEACHER_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=1500).read())
            txt = r["choices"][0]["message"]["content"]; u = r.get("usage", {})
            with open(f"{runs}/teacher_calls.jsonl", "a") as f:
                f.write(json.dumps({"t": time.time(), "tag": tag, "attempt": attempt, "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"), "finish": r["choices"][0].get("finish_reason")}) + "\n")
            return txt
        except Exception as e:
            code = getattr(e, "code", None); msg = f"{type(e).__name__} {code or ''} {str(e)[:200]}"
            with open(f"{runs}/teacher_retries.jsonl", "a") as f:
                f.write(json.dumps({"t": time.time(), "tag": tag, "attempt": attempt, "err": msg, "sleep": delay}) + "\n")
            if code in (400, 401, 403, 404) or time.time() - t_start > 1800:
                raise
            time.sleep(delay); delay = min(delay * 2, 300)


def parse_json_obj(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m: return None
    s = m.group(0)
    for cand in (s, re.sub(r"```(json)?", "", s)):
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def leakage_gate(edits, min_len=40):
    """no artefact may contain a 40-char window of any D_off task text, any T-id, or anything that looks like a quoted answer; -> list of hits"""
    texts = []
    for k in ("price_table_spec_md", "interpretation_guide_md"):
        if isinstance(edits.get(k), str): texts.append(edits[k])
    for b, t in (edits.get("rules") or {}).items():
        if isinstance(t, str): texts.append(t)
    for b, d in (edits.get("prompt_variants") or {}).items():
        for s, t in (d or {}).items():
            if isinstance(t, str): texts.append(t)
    blob = "\n".join(texts); hits = []
    if re.search(r"\b[A-Z]{3}-T\d{2}\b", blob): hits.append("T-id")
    if os.environ.get("SYMBIOSYS_S2_SKIP_TASK_GATE"):
        return hits
    norm = lambda s: re.sub(r"\s+", " ", s).lower()
    nb = norm(blob)
    for b in C.BENCHES:
        for iid in C.items(b):
            try:
                t = norm(C.task_text(b, iid))
            except Exception:
                continue
            for i in range(0, max(1, len(t) - min_len), 20):
                if t[i:i + min_len] in nb:
                    hits.append(f"{b}:{iid}@{i}"); break
    return hits


def examine(state, round_data, base_data, meta, runs, tag, dry=False, controls=None, uptake_obj=None):
    import uptake as U
    if uptake_obj is None and controls is not None:
        uptake_obj = U.compute(round_data, controls.get("C3_placebo"), {b: {} for b in C.BENCHES}, None, base_data)
    prompt, counts = build_prompt(state, round_data, base_data, meta, controls, uptake_obj)
    open(f"{runs}/examiner_prompt_{tag}.md", "w").write(prompt)
    if dry:
        edits = {"change_summary": "DRY: no Opus call; artefacts unchanged except an evidence-log line", "evidence_counts": counts,
                 "interpretation_guide_md": state["artefacts"]["interpretation_guide"]["text"].replace("(none yet)", f"- dry round {tag}: kept {counts['kept']} lost {counts['lost']} redundant {counts['redundant']} stay_l {counts['stay_l']}"),
                 "price_table_spec_md": "", "rules": {}, "prompt_variants": {}, "composer_tier": state.get("composer_tier", "S")}
    else:
        txt = teacher(prompt, tag, runs); open(f"{runs}/examiner_raw_{tag}.txt", "w").write(txt); edits = parse_json_obj(txt)
        if not isinstance(edits, dict):
            return None, counts, ["unparseable"]
    hits = leakage_gate(edits)
    return edits, counts, hits


if __name__ == "__main__":
    if sys.argv[1] == "prompt":
        rd, bd, st = sys.argv[2], sys.argv[3], json.load(open(sys.argv[4]))
        p, c = build_prompt(st, load_round(rd), load_round(bd), {"condition": "offline", "bg_pool": "?", "bg_target": "?", "bg_measured": "?", "conc": "?", "elastic_ok": "?", "ab_paths": []}, None, None)
        print(p); print(json.dumps(c), file=sys.stderr)
