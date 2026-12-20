#!/usr/bin/env python3
"""Serving-state table builder. Per model pool: in-flight and waiting requests, current per-output-token latency, the
calibrated idle reference (per-token latency and TTFT), slowdown = current / idle, and a band label. Sources in order of
preference: (1) the gateway control API /status, (2) the gateway request log tail, (3) an in-flight model.
Also calibrates the idle references (calib_idle) and records SymbioSys' own in-flight calls."""
import json, os, re, time, hashlib, inspect, urllib.request
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)

HOME = os.path.expanduser("~")
STATUS_URL = os.environ.get("SYMBIOSYS_S2_STATUS_URL", "http://127.0.0.1:8370/status")
REQ_LOG = os.environ.get("SYMBIOSYS_S2_REQ_LOG", f"{WORK}/logs/gateway/requests.jsonl")
IDLE_REFS_FILE = os.environ.get("SYMBIOSYS_S2_IDLE_REFS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "idle_refs.json"))
POOLS = ("S", "M", "L")
POOL_DESC = {"S": {"model": "Qwen3.6-35B-A3B (MoE)", "gpus": 1}, "M": {"model": "Qwen3.8-27B-FP8 (dense)", "gpus": 1}, "L": {"model": "Qwen3.8-Flash-Next-FP8", "gpus": 2}}

DEFAULT_IDLE = {"S": {"s_per_tok": 0.0042, "ttft_s": 0.15}, "M": {"s_per_tok": 0.0044, "ttft_s": 0.20}, "L": {"s_per_tok": 0.0050, "ttft_s": 0.40}}
DEFAULT_IDLE_SOURCE = "default: elastic/config.json idle_s_per_tok (gateway-measured); ttft placeholders (not yet calibrated)"
PF_CAP_TOK_S = {"S": 50000.0, "M": 2000.0, "L": 25000.0}
LONG_PROMPT_TOK = 8000
MIN_OUT_TOK = 256
OWN_CALLS_FILE = os.environ.get("SYMBIOSYS_S2_OWN_CALLS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "own_calls.jsonl"))
OWN_MATCH_S = 1.5

DEFAULT_SPEC = {
    "fields": ["pool", "model", "in_flight", "waiting", "idle_ms_per_tok", "cur_ms_per_tok", "slowdown_x", "gw_lat_ratio", "n_samples", "band", "ttft_est_s", "prefill_tok_s", "prefill_x", "long_prompts_60s"],
    "format": "table",
    "slowdown_source": ["request_log", "gateway_lat_ratio", "inflight_model"],
    "window_s": 60,
    "decimals": 2,
    "inflight_slope": {"S": 0.031, "M": 0.15, "L": 0.037},
    "bands": [[0.0, 1.5, "normal"], [1.5, 2.0, "consider offloading"], [2.0, 1e9, "offload more"]],
    "note": "slowdown_x = idle-normalised request latency of the pool over the last 60 s ((latency - idle TTFT) / (idle s/token x output tokens); 1.0 = idle; includes queueing AND prefill); gw_lat_ratio = the gateway's raw per-output-token ratio (the load controller's figure); prefill_x = recent prompt-token throughput / the pool's prefill capacity (M saturates on LONG prompts long before its in-flight count looks high)",
    "presentation": "raw", "verbosity": "verbose", "idle_column": True, "order": "table_first",
}

_CACHE = {"t": 0.0, "status": None, "req": None}


def load_spec(text=None):
    """spec text (markdown with one ```json block) -> dict (DEFAULT_SPEC keys filled in). None/invalid -> DEFAULT_SPEC."""
    spec = json.loads(json.dumps(DEFAULT_SPEC))
    if text:
        m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
        if m:
            try:
                d = json.loads(m.group(1))
                for k, v in d.items():
                    if k in spec:
                        spec[k] = v
            except Exception:
                pass
    spec["fields"] = [f for f in spec["fields"] if isinstance(f, str)] or DEFAULT_SPEC["fields"]
    if spec.get("presentation") not in PRESENTATIONS: spec["presentation"] = "raw"
    spec["slowdown_source"] = ["request_log", "inflight_model"]
    try:
        spec["decimals"] = max(2, int(spec.get("decimals", 2)))
    except Exception:
        spec["decimals"] = 2
    if spec.get("order") not in ("table_first", "guide_first"): spec["order"] = "table_first"
    return spec


def spec_md5(text):
    return hashlib.md5((text or "").encode()).hexdigest()


def fetch_status(url=STATUS_URL, timeout=3.0):
    try:
        return json.loads(urllib.request.urlopen(url, timeout=timeout).read())
    except Exception as e:
        return {"_err": repr(e)[:160]}


def idle_refs(path=IDLE_REFS_FILE):
    if os.path.exists(path):
        try:
            d = json.load(open(path))
            if all(p in d for p in POOLS):
                return d
        except Exception:
            pass
    return {p: dict(DEFAULT_IDLE[p], source=DEFAULT_IDLE_SOURCE) for p in POOLS}


def snapshot(status):
    """/status JSON -> per-pool telemetry (no task input)."""
    snap = {"t": time.time(), "ok": isinstance(status, dict) and "pools" in status}
    for p in POOLS:
        pool = (status.get("pools") or {}).get(p) if snap["ok"] else None
        if not pool:
            snap[p] = {"gw_inflight": None, "running": None, "waiting": None, "lat_s_per_tok": None, "lat_ratio": None, "n_lat": 0, "n_awake": None, "states": {}, "elastic_awake": None}
            continue
        reps = pool.get("replicas") or []; sig = pool.get("signals") or {}
        snap[p] = {"gw_inflight": sum((r.get("gw_inflight") or 0) for r in reps), "running": sum((r.get("running") or 0) for r in reps),
                   "waiting": sum((r.get("waiting") or 0) for r in reps), "lat_s_per_tok": sig.get("lat_s_per_tok"), "lat_ratio": sig.get("lat_ratio"),
                   "n_lat": sig.get("n_lat") or 0, "n_awake": sig.get("n_awake"), "states": {r.get("name"): r.get("state") for r in reps},
                   "elastic_awake": any(r.get("elastic") and r.get("state") == "AWAKE" for r in reps)}
    return snap


def own_calls(window_s, now, path=OWN_CALLS_FILE, tail_bytes=2_000_000):
    """ledger entries of the policy's own decision calls inside the window -> {pool: [(end, completion_tokens), ...]}"""
    out = {p: [] for p in POOLS}
    if not os.path.exists(path): return out
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); size = f.tell(); off = max(0, size - tail_bytes); f.seek(off); data = f.read().decode("utf-8", "ignore")
    except Exception:
        return out
    lines = data.splitlines()
    for ln in (lines[1:] if off > 0 else lines):
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if r.get("pool") in out and (r.get("end") or 0) >= now - window_s - OWN_MATCH_S: out[r["pool"]].append((float(r["end"]), int(r.get("completion_tokens") or 0)))
    return out


def is_own(r, own):
    e = r.get("end") or 0; o = (r.get("usage") or {}).get("completion_tokens") or 0
    return any(abs(e - e2) < OWN_MATCH_S and o == o2 for e2, o2 in own.get(r.get("model"), []))


def request_log_stats(window_s=60, path=REQ_LOG, now=None, refs=None, tail_bytes=400_000, exclude_own=True, own=None):
    """gateway requests.jsonl tail -> per pool {n, med_s_per_tok, ttft_est_s} over the last window_s (completed requests, >= 64 output tokens
    for the per-token figure). ttft_est = median(lat_s - completion_tokens x med_s_per_tok) clipped at 0 (queueing + prefill)."""
    now = now or time.time(); out = {p: {"n": 0, "med_s_per_tok": None, "ttft_est_s": None, "prefill_tok_s": 0.0, "long_prompts": 0, "own_excluded": 0, "own_in_window": 0} for p in POOLS}
    own = own if own is not None else (own_calls(window_s, now) if exclude_own else {p: [] for p in POOLS})
    for p in POOLS: out[p]["own_in_window"] = sum(1 for e, _ in own.get(p, []) if now - window_s <= e <= now + OWN_MATCH_S)
    if not os.path.exists(path):
        return out
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - tail_bytes)); data = f.read().decode("utf-8", "ignore")
    except Exception:
        return out
    rows = {p: [] for p in POOLS}
    for ln in data.splitlines()[1:]:
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if r.get("status") != 200 or r.get("model") not in rows or (r.get("end") or 0) < now - window_s:
            continue
        u = r.get("usage") or {}; o = u.get("completion_tokens") or 0; lat = r.get("lat_s"); pt = u.get("prompt_tokens") or 0
        out[r["model"]]["prefill_tok_s"] += pt / float(window_s); out[r["model"]]["long_prompts"] += int(pt >= LONG_PROMPT_TOK)
        if is_own(r, own):
            out[r["model"]]["own_excluded"] += 1; continue
        if lat is None:
            continue
        rows[r["model"]].append((lat, o))
    for p, rs in rows.items():
        out[p]["n"] = len(rs); ref = (refs or DEFAULT_IDLE)[p]; a = float(ref.get("ttft_s") or 0.0); b = float(ref["s_per_tok"])
        ratios = sorted((lat - a) / (b * o) for lat, o in rs if o >= MIN_OUT_TOK and lat > a)
        if ratios:
            out[p]["ratio_med"] = ratios[len(ratios) // 2]; out[p]["ratio_n"] = len(ratios)
            out[p]["med_s_per_tok"] = out[p]["ratio_med"] * b
            tt = sorted(max(0.0, lat - o * out[p]["med_s_per_tok"]) for lat, o in rs)
            out[p]["ttft_est_s"] = tt[len(tt) // 2]
    return out


def band(x, spec):
    if x is None:
        return "unknown"
    for lo, hi, name in spec.get("bands") or DEFAULT_SPEC["bands"]:
        if lo <= x < hi:
            return name
    return "offload more"


def build(status, refs=None, spec=None, req_stats=None):
    """-> rows (one per pool). Pure function of its arguments: no task text, no case identity."""
    spec = spec or load_spec(None); refs = refs or idle_refs(); snap = snapshot(status); rows = []
    for p in POOLS:
        s = snap[p]; ref = refs[p]; idle_spt = float(ref["s_per_tok"]); cur = None; src = None
        nsamp = None
        for source in spec.get("slowdown_source") or DEFAULT_SPEC["slowdown_source"]:
            if source == "gateway_lat_ratio" and s.get("lat_s_per_tok") and (s.get("n_lat") or 0) >= 3:
                cur = float(s["lat_s_per_tok"]); src = "gateway"; nsamp = s.get("n_lat"); break
            if source == "request_log" and req_stats and (req_stats.get(p) or {}).get("ratio_n", 0) >= 3:
                cur = float(req_stats[p]["med_s_per_tok"]); src = "request_log"; nsamp = req_stats[p]["ratio_n"]; break
            if source == "inflight_model" and s.get("gw_inflight") is not None:
                n = float(s["gw_inflight"] or 0) + float(s.get("waiting") or 0)
                cur = idle_spt * (1.0 + float((spec.get("inflight_slope") or DEFAULT_SPEC["inflight_slope"]).get(p, 0.05)) * n); src = "inflight_model"; break
        slow = (cur / idle_spt) if (cur and idle_spt) else None
        req_log_x = round(slow, 2) if (slow is not None and src == "request_log") else None
        if s.get("gw_inflight") is not None and (s.get("gw_inflight") or 0) == 0 and (s.get("waiting") or 0) == 0:
            slow = 1.0; src = "telemetry_gate"
        elif slow is not None and src == "inflight_model" and (s.get("gw_inflight") or 0) == 0:
            slow = 1.0
        ttft = (req_stats or {}).get(p, {}).get("ttft_est_s") if req_stats else None
        pf = (req_stats or {}).get(p, {}).get("prefill_tok_s") if req_stats else None
        pfx = round(pf / PF_CAP_TOK_S[p], 2) if pf is not None else None
        rows.append({"pool": p, "model": POOL_DESC[p]["model"], "gpus": POOL_DESC[p]["gpus"], "in_flight": s.get("gw_inflight"), "waiting": s.get("waiting"),
                     "running": s.get("running"), "idle_ms_per_tok": round(idle_spt * 1000, 2), "cur_ms_per_tok": round(cur * 1000, 2) if cur else None,
                     "slowdown_x": round(slow, int(spec.get("decimals", 2))) if slow is not None else None, "band": band(slow, spec),
                     "ttft_est_s": round(ttft, 2) if ttft is not None else None, "ttft_idle_s": ref.get("ttft_s"),
                     "ttft_x": round(ttft / ref["ttft_s"], 2) if (ttft is not None and ref.get("ttft_s")) else None,
                     "prefill_tok_s": round(pf) if pf is not None else None, "prefill_x": pfx, "long_prompts_60s": (req_stats or {}).get(p, {}).get("long_prompts") if req_stats else None,
                     "gw_lat_ratio": round(float(s["lat_ratio"]), 2) if s.get("lat_ratio") is not None else None,
                     "req_log_x": req_log_x, "own_excluded": (req_stats or {}).get(p, {}).get("own_excluded") if req_stats else None, "own_in_window": (req_stats or {}).get(p, {}).get("own_in_window") if req_stats else None,
                     "elastic_awake": s.get("elastic_awake"), "source": src, "n_samples": nsamp if nsamp is not None else s.get("n_lat")})
    return rows


PRESENTATIONS = ("raw", "bands", "ranked", "step_hints")
BAND_RANK = {"normal": 0, "consider offloading": 1, "offload more": 2, "unknown": 3}


def render(rows, spec=None, steps=None):
    """rows -> the <price_table> block. spec json keys: presentation raw|bands|ranked|step_hints, verbosity terse|verbose, idle_column bool,
    format table|lines, fields, note. `steps` = [(step_name, template_tier)] from the TEMPLATE (never the task) for step_hints."""
    spec = spec or load_spec(None); fields = list(spec["fields"]); pres = spec.get("presentation", "raw")
    if spec.get("verbosity", "verbose") == "terse":
        fields = [f for f in fields if f not in ("model", "idle_ms_per_tok", "cur_ms_per_tok", "ttft_est_s", "ttft_idle_s", "ttft_x", "waiting")]
        for f in ("gw_lat_ratio", "prefill_x", "long_prompts_60s"):
            if f not in fields: fields.append(f)
    if spec.get("idle_column", True) is False:
        fields = [f for f in fields if f not in ("idle_ms_per_tok", "cur_ms_per_tok", "ttft_idle_s")]
    fmt = lambda v: "n/a" if v is None else (f"{v:.{int(spec.get('decimals', 2))}f}" if isinstance(v, float) else str(v))
    lines = ["<price_table>"]
    if spec.get("note") and spec.get("verbosity", "verbose") != "terse":
        lines.append(f"# {spec['note']}")
    if pres == "bands":
        for r in rows:
            lines.append(f"{r['pool']}: {r['band']}" + (f" ({fmt(r.get('slowdown_x'))}x)" if spec.get("verbosity", "verbose") != "terse" else ""))
    elif pres == "ranked":
        order = sorted(rows, key=lambda r: (BAND_RANK.get(r["band"], 3), r.get("slowdown_x") or 9))
        lines.append("pools ranked by current speed (best first): " + " > ".join(f"{r['pool']} ({fmt(r.get('slowdown_x'))}x, {r['band']})" for r in order))
        slow = [r["pool"] for r in rows if r["band"] in ("consider offloading", "offload more")]
        lines.append(("avoid when possible: " + ", ".join(slow)) if slow else "no pool is slowed down: keep the template's tiers")
    else:
        if spec.get("format", "table") == "table":
            lines.append("| " + " | ".join(fields) + " |"); lines.append("|" + "---|" * len(fields))
            for r in rows:
                lines.append("| " + " | ".join(fmt(r.get(f)) for f in fields) + " |")
        else:
            for r in rows:
                lines.append("; ".join(f"{f}={fmt(r.get(f))}" for f in fields))
        if pres == "step_hints" and steps:
            byp = {r["pool"]: r for r in rows}; normal = [r["pool"] for r in sorted(rows, key=lambda r: r.get("slowdown_x") or 9) if r["band"] == "normal"]
            lines.append("per-step hints (template tier -> suggestion from the bands above; the guide says what each step may do):")
            for name, tier in steps:
                b = byp.get(tier, {}).get("band", "unknown")
                if b == "normal" or b == "unknown":
                    lines.append(f"- {name} (tier {tier}, {b}): keep")
                elif b == "consider offloading":
                    lines.append(f"- {name} (tier {tier}, {b}): consider {', '.join(p for p in normal if p != tier) or 'no normal pool'} if the guide allows this step to move")
                else:
                    lines.append(f"- {name} (tier {tier}, {b}): move to {', '.join(p for p in normal if p != tier) or 'no normal pool'} if the guide allows; else keep with review")
    lines.append("</price_table>")
    return "\n".join(lines)


def get_table(spec_text=None, synthetic_file=None, synthetic_cond=None, cache_s=2.0, refs=None, steps=None):
    """-> (block_text, rows, snapshot). Live: /status + requests.jsonl, cached for cache_s seconds process-wide (many steps share one snapshot).
    synthetic_file (dry runs / tests): a JSON {"status": <status-like>} or {"block": "<price_table>..."}; synthetic_cond: name for synth_status().
    steps: [(step, template_tier)] for the step_hints presentation (template information only)."""
    spec = load_spec(spec_text); refs = refs or idle_refs()
    if synthetic_file:
        d = json.load(open(synthetic_file))
        if "block" in d:
            return d["block"], d.get("rows") or [], {"synthetic": True}
        st = d["status"]; req = d.get("req_stats")
    elif synthetic_cond:
        st = synth_status(synthetic_cond); req = None
    else:
        now = time.time()
        if now - _CACHE["t"] > cache_s or _CACHE["status"] is None:
            _CACHE["status"] = fetch_status(); _CACHE["req"] = request_log_stats(spec.get("window_s", 60), refs=refs); _CACHE["t"] = now
        st, req = _CACHE["status"], _CACHE["req"]
    if synthetic_cond and req is None:
        req = {p: {"n": 6, "ratio_n": 6, "ratio_med": (SYNTH[synthetic_cond][2] if p == SYNTH[synthetic_cond][0] else 1.05), "med_s_per_tok": float(refs[p]["s_per_tok"]) * (SYNTH[synthetic_cond][2] if p == SYNTH[synthetic_cond][0] else 1.05),
                   "ttft_est_s": float(refs[p].get("ttft_s") or 0.0) * (SYNTH[synthetic_cond][2] if p == SYNTH[synthetic_cond][0] else 1.0),
                   "prefill_tok_s": (0.9 * PF_CAP_TOK_S[p] if p == SYNTH[synthetic_cond][0] else 0.1 * PF_CAP_TOK_S[p]), "long_prompts": 0} for p in POOLS}
    rows = build(st, refs, spec, req)
    snap = snapshot(st); snap["slowdown"] = {r["pool"]: r["slowdown_x"] for r in rows}; snap["band"] = {r["pool"]: r["band"] for r in rows}
    snap["own_calls"] = {r["pool"]: {"ledger_in_window": r.get("own_in_window"), "matched_excluded": r.get("own_excluded"), "source": r.get("source")} for r in rows}
    return render(rows, spec, steps), rows, snap


def snapshot_cached(cache_s=2.0, refs=None, spec_text=None):
    """light-weight per-step snapshot (same cache as get_table): {pool: slowdown_x}, in-flight, elastic states."""
    _, rows, snap = get_table(spec_text=spec_text, cache_s=cache_s, refs=refs,
                              synthetic_file=os.environ.get("SYMBIOSYS_S2_PRICE_TABLE_FILE") or None, synthetic_cond=os.environ.get("SYMBIOSYS_S2_SYNTH_COND") or None)
    return {"t": round(time.time(), 3), "slowdown": snap.get("slowdown"), "band": snap.get("band"),
            "in_flight": {p: snap.get(p, {}).get("gw_inflight") for p in POOLS}, "elastic_awake": {p: snap.get(p, {}).get("elastic_awake") for p in POOLS}}


SYNTH = {
    "idle": (None, 0, 1.0), "L-medium": ("L", 32, 2.2), "L-heavy": ("L", 64, 3.2), "S-busy": ("S", 48, 2.5), "M-busy": ("M", 12, 2.5)}


def synth_status(cond, own_inflight=2):
    """a /status-shaped payload for a named background condition (dry runs and tests only; never used in learning rounds)."""
    pool_, n, ratio = SYNTH[cond]
    st = {"run": "synthetic", "pools": {}}
    for p in POOLS:
        busy = (p == pool_); idle = DEFAULT_IDLE[p]["s_per_tok"]
        inflight = (n + own_inflight) if busy else own_inflight
        st["pools"][p] = {"replicas": [{"name": f"{p}_base", "elastic": False, "state": "AWAKE", "gw_inflight": inflight, "running": float(inflight), "waiting": 0.0},
                                       {"name": f"{p}_el", "elastic": True, "state": "ASLEEP", "gw_inflight": 0, "running": 0.0, "waiting": 0.0}],
                          "signals": {"lat_s_per_tok": idle * (ratio if busy else 1.05), "lat_ratio": (ratio if busy else 1.05), "n_lat": 12 if busy else 4, "n_awake": 1}}
    return st


def _probe(pool, max_tokens, timeout=300):
    """one synthetic probe through the pool's GATEWAY data port (the path the controller's samples take), ignore_eos -> exactly max_tokens output"""
    body = {"model": pool, "messages": [{"role": "user", "content": "Write a clear 300-word explanation of how the merge sort algorithm works, including its time complexity."}],
            "max_tokens": max_tokens, "temperature": 0.0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{GW_PORTS[pool]}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); r = json.loads(urllib.request.urlopen(req, timeout=timeout).read()); lat = time.time() - t0
    return lat, int((r.get("usage") or {}).get("completion_tokens") or max_tokens)


GW_PORTS = {"S": 8321, "M": 8322, "L": 8323}


def calib_idle(out=IDLE_REFS_FILE, lengths=(128, 512, 1024), reps=2):
    """The first request is idle. Refuses unless gw in-flight == 0 on every pool. Per pool: reps probes at each output length
    (ignore_eos), least-squares fit lat = a + b*out -> b = idle s per output token, a = idle TTFT (+ fixed overhead). Same estimator as the live
    signal (request_log ratio = (lat - a)/(b*out)) -> an idle pool reads 1.0 for any output length. Writes idle_refs.json."""
    st = fetch_status(); snap = snapshot(st)
    busy = {p: snap[p]["gw_inflight"] for p in POOLS if (snap[p]["gw_inflight"] or 0) > 0}
    if busy:
        raise SystemExit(f"refusing idle calibration: pools not idle {busy}")
    refs = {}
    for p in POOLS:
        pts = []
        for L in lengths:
            for _ in range(reps):
                pts.append(_probe(p, L))
        n = len(pts); sx = sum(o for _, o in pts); sy = sum(l for l, _ in pts); sxx = sum(o * o for _, o in pts); sxy = sum(l * o for l, o in pts)
        b = (n * sxy - sx * sy) / (n * sxx - sx * sx); a = max(0.0, (sy - b * sx) / n)
        resid = [l - (a + b * o) for l, o in pts]
        refs[p] = {"s_per_tok": round(b, 6), "ttft_s": round(a, 3), "n": n, "lengths": list(lengths), "reps": reps, "points": [[round(l, 3), o] for l, o in pts],
                   "resid_max_s": round(max(abs(x) for x in resid), 3), "source": f"calib-idle {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} (first-request-is-idle; gw in-flight 0 on all pools; fit lat = a + b*out over {lengths} x {reps} via gateway ports)"}
        print(p, json.dumps({k: refs[p][k] for k in ("s_per_tok", "ttft_s", "n", "resid_max_s")}))
    json.dump(refs, open(out, "w"), indent=1); return refs


def idle_check(lo=0.9, hi=1.1, probes=(512, 1024)):
    """Readiness check: on the idle box, after calib-idle, send 3 probes per pool (so the 60-s window has samples), then read the live
    table; every pool must read slowdown_x in [lo, hi]. Prints slowdown_x, gw_lat_ratio (the controller's raw figure) and n per pool. -> bool"""
    for p in POOLS:
        for L in (probes[0], probes[1], probes[0]):
            _probe(p, L)
    _CACHE["t"] = 0.0
    txt, rows, snap = get_table(None)
    ok = True
    for r in rows:
        good = r["slowdown_x"] is not None and lo <= r["slowdown_x"] <= hi
        ok &= good
        print(f"IDLE CHECK {r['pool']}: slowdown_x {r['slowdown_x']} (source {r['source']}, n {r['n_samples']}) gw_lat_ratio {r['gw_lat_ratio']} -> {'OK' if good else 'FAIL'}")
    print(txt); print("IDLE CHECK", "PASS" if ok else "FAIL"); return ok


def api_has_no_task_input():
    """used by the unit test: none of the public builders accepts a task/case/problem/question argument."""
    bad = []
    for fn in (build, render, get_table, snapshot, snapshot_cached, request_log_stats, synth_status, load_spec):
        for name in inspect.signature(fn).parameters:
            if re.search(r"task|case|problem|question|item|prompt", name, re.I):
                bad.append(f"{fn.__name__}({name})")
    return bad


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "live"
    spec_text = open(sys.argv[2]).read() if len(sys.argv) > 2 and os.path.exists(sys.argv[2]) else None
    if mode == "live":
        txt, rows, snap = get_table(spec_text); print(txt); print(json.dumps({"elastic_awake": {p: snap[p]["elastic_awake"] for p in POOLS}}))
    elif mode == "synth":
        txt, rows, snap = get_table(spec_text, synthetic_cond=sys.argv[3] if len(sys.argv) > 3 else "L-heavy"); print(txt)
    elif mode == "calib-idle":
        calib_idle()
    elif mode == "idle-check":
        sys.exit(0 if idle_check() else 4)
    else:
        raise SystemExit("usage: serving_state.py live [spec.md] | synth [spec.md] <cond> | calib-idle | idle-check")
