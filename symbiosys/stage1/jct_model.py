"""Predicted online JCT of a measured request, used by the idle per-step tier A/B measurement (measure.py).

Per call:    t(tier, prompt, out) = a[tier] + prompt / PF[tier] + out * d[tier] / 1000
  L:    d_L is linear in the L-pool prefill demand of the flow set (k tok/s at the evaluation arrival rate), clamped to [12, 90] ms.
  S, M: d_P = D0 + SLOPE * max(0, N_P - N0) with N_P the predicted concurrent service on the pool (Little's law), clamped to
        [D0, DMAX]; a_P grows with N_P and carries a bounded M/M/c-style waiting term.
Per request: sequential steps add up; consecutive calls of one step (samples, parallel consumers) count once (max); gather
rounds are sequential. The constants were fitted on measured runs of the serving stack used in the paper (8x B200, the
S/M/L models of serving/configs/); on other hardware they are an approximation."""
import glob, json, os, statistics as st

A = {"S": 0.5, "M": 0.4, "L": 6.0}                      # per-call intercept (s)
PF = {"S": 50000.0, "M": 2000.0, "L": 25000.0}          # per-call prefill rate (tok/s)
D0 = {"S": 5.0, "M": 8.0}; SLOPE_N = {"S": 0.3, "M": 1.2}; N0 = 2.0; DMAX = {"S": 40.0, "M": 140.0}   # ms per output token
QCAP = {"S": 32.0, "M": 12.0}                           # headroom slots per single-replica pool
L_MS_AT = (41.1, 16.8), (69.6, 41.0)                    # (L prefill demand k tok/s, L ms per output token) calibration points
LAMBDA = 2.0                                            # evaluation arrival rate (requests/s)
WAIT_CAP = 12.0                                         # waiting multiple cap (rho >= 0.92)
WAIT_MAX_S = 30.0                                       # cap on the per-call waiting of an overloaded S/M pool (300 s arrival window)
DEFAULT_LOADS = {"pf_k": 69.6, "N": {"S": 2.0, "M": 2.0, "L": None}, "source": "default"}


def d_L(pf_demand_k):
    (x0, y0), (x1, y1) = L_MS_AT; s = (y1 - y0) / (x1 - x0)
    return min(90.0, max(12.0, y0 + s * (pf_demand_k - x0)))


def d_sm(pool, n):
    return min(DMAX[pool], D0[pool] + SLOPE_N[pool] * max(0.0, (n or 0) - N0))


def wait_factor(tier, loads):
    """waiting multiple of one service time: rho = service-seconds demanded per second / headroom slots; w = rho/(1-rho), capped"""
    if tier == "L": return 0.0
    ns = (loads.get("N_svc") or loads["N"]).get(tier) or 0; rho = ns / QCAP[tier]
    return min(WAIT_CAP, rho / (1 - rho)) if rho < 1 else WAIT_CAP


def a_of(tier, loads):
    if tier == "L": return A["L"]
    ns = (loads.get("N_svc") or loads["N"]).get(tier) or 0; Q = QCAP[tier]; a = A[tier] * (1 + min(ns, Q) / Q)
    w = wait_factor(tier, loads)
    if w > 0:
        svc = (loads.get("svc") or {}).get(tier) or (300 * d_sm(tier, ns) / 1000.0 + 1000 / PF[tier]); a += min(WAIT_MAX_S, w * svc)
    return a


def d_of(tier, loads):
    return d_L(loads["pf_k"]) if tier == "L" else d_sm(tier, min((loads.get("N_svc") or loads["N"]).get(tier) or 0, 4 * QCAP[tier]))


def tier_of(c):
    t = str(c.get("tier") or c.get("model") or "L")[:1].upper()
    return t if t in ("S", "M", "L") else "L"


def call_time(tier, prompt, out, loads):
    return a_of(tier, loads) + (prompt or 0) / PF[tier] + (out or 0) * d_of(tier, loads) / 1000.0


def request_time(calls, loads):
    t = 0.0; i = 0
    while i < len(calls):
        j = i
        while j + 1 < len(calls) and calls[j + 1].get("step") == calls[i].get("step") and calls[i].get("step") not in (None, "gather"): j += 1
        t += max(call_time(tier_of(c), c.get("in"), c.get("out"), loads) for c in calls[i:j + 1])
        i = j + 1
    return t


def load_recs(d):
    """per-case outputs (calls) of one run directory"""
    out = []
    for f in glob.glob(f"{d}/*.json"):
        if f.endswith(("round.json", "summary.json", "state.json", "proposal.json")) or "proposal_failed" in f: continue
        try: r = json.load(open(f))
        except Exception: continue
        if isinstance(r.get("calls"), list): out.append({"item": r.get("case_id"), "calls": r["calls"], "wall": r.get("wall_s")})
    return out


def set_loads(recs_by_bench, iters=6):
    """predicted per-pool load of a flow set (one run directory per application) at the evaluation arrival rate"""
    lp = {b: st.mean(sum((c.get("in") or 0) for c in r["calls"] if tier_of(c) == "L") for r in recs) for b, recs in recs_by_bench.items()}
    loads = {"pf_k": LAMBDA * st.mean(lp.values()) / 1000.0, "N": {"S": 2.0, "M": 2.0, "L": 2.0}, "svc": {}, "N_svc": {"S": 0.0, "M": 0.0, "L": 0.0}}
    for _ in range(iters):
        N = {}; svc = {}
        for P in ("S", "M", "L"):
            cs = [c for recs in recs_by_bench.values() for r in recs for c in r["calls"] if tier_of(c) == P]
            d_p = d_L(loads["pf_k"]) if P == "L" else d_sm(P, min(loads["N_svc"][P], 4 * QCAP[P]))
            svc_call = lambda c: (c.get("in") or 0) / PF[P] + (c.get("out") or 0) * d_p / 1000.0 + (A["L"] if P == "L" else 0.0)
            busy = [st.mean(sum(svc_call(c) for c in r["calls"] if tier_of(c) == P) for r in recs) for recs in recs_by_bench.values()]
            N[P] = LAMBDA * st.mean(busy)
            svc[P] = st.mean(svc_call(c) for c in cs) if cs else None
        loads["N_svc"] = N; loads["svc"] = {k: (round(v, 3) if v is not None else None) for k, v in svc.items()}
        loads["N"] = {P: (N[P] * (1 + (wait_factor(P, loads) if P != "L" else 0.0))) for P in N}
    loads["d_ms"] = {"S": round(d_sm("S", loads["N"]["S"]), 2), "M": round(d_sm("M", loads["N"]["M"]), 2), "L": round(d_L(loads["pf_k"]), 2)}
    loads["N"] = {k: round(v, 2) for k, v in loads["N"].items()}; loads["N_svc"] = {k: round(v, 2) for k, v in loads["N_svc"].items()}
    loads["wait_factor"] = {P: round(wait_factor(P, loads), 2) for P in ("S", "M")}; loads["pf_k"] = round(loads["pf_k"], 2)
    return loads
