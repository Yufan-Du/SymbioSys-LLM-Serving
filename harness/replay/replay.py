#!/usr/bin/env python3
# Replay client: launch symbiosys/online/run_one.sh <bench> <case_id> <out> at each arrival time of an arrival file
# (identical list for every system); each request runs in its own process group. File names use case_id with '/' -> '__'.
#   PER_REQ_CUTOFF_S (env, paper: 900): per-request limit measured from each request's own arrival: SIGTERM to its process group at
#     arrival + PER_REQ_CUTOFF_S, SIGKILL 20 s later; marked cut (scored q = 0 and JCT = PER_REQ_CUTOFF_S by scoring/score_run.py).
#     Must be >= the arrival window (asserted): the per-request check runs in the wait loop after the last arrival.
#   GLOBAL_CUTOFF_S (env, paper: 1200 = 300 s window + 900 s): backstop measured from replay start; every request still running is
#     terminated (SIGTERM to its group, SIGKILL after 20 s) and marked cut. Unset: window + cap safety cap (SIGKILL).
#   SYSTEM_RUNNER (env): per-request command instead of symbiosys/online/run_one.sh (called as <runner> <bench> <case_id> <out>).
# Writes <outdir>/_replay.json: arrival sha1/lambda/seed/split, occupancy at start, env, per-request rows (t_arrival, jct, finished,
# cut, cut_at, status, par_fanout), per_request_cutoff_s, global_cutoff_s, t0_abs, wall_total.
# usage: python replay.py <system> <arrivals.json> <outdir> [cap_s=10800]
import json, os, sys, time, subprocess, signal, urllib.request, re, collections, threading
sysname, arr_f, outd = sys.argv[1], sys.argv[2], sys.argv[3]; cap = float(sys.argv[4]) if len(sys.argv) > 4 else 10800
A = json.load(open(arr_f)); os.makedirs(outd, exist_ok=True)
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN = os.environ.get("SYSTEM_RUNNER", "").split() or [os.path.join(ROOT, "symbiosys", "online", "run_one.sh")]
E = os.environ.get
POOL_PORTS = [int(E(k, d)) for k, d in (("PORT_S", 8101), ("PORT_M", 8102), ("PORT_L", 8103), ("PORT_S_EL", 8361), ("PORT_M_EL", 8362), ("PORT_L_EL", 8363))]
def occ():
    n = 0.0
    for p in POOL_PORTS:   # base + elastic vLLM replicas
        try:
            t = urllib.request.urlopen(f"http://127.0.0.1:{p}/metrics", timeout=4).read().decode()
            n += sum(float(x) for x in re.findall(r'^vllm:num_requests_(?:running|waiting)\{[^}]*\}\s+([0-9.e+]+)', t, re.M))
        except Exception: pass
    return n
fname = lambda a: f"{outd}/{a['idx']:03d}_{a['bench']}_{a['case_id'].replace('/', '__')}.json"
meta = {"system": sysname, "sha1": A["sha1"], "lambda": A["lambda"], "seed": A["seed"], "split": A.get("split"), "occupancy_at_start": occ(),
        # env passed unchanged to every request (rt_run.py applies the per-system PAR_FANOUT default and records the effective value)
        "env_PAR_FANOUT": os.environ.get("PAR_FANOUT"), "env_RUN_DEADLINE_S": os.environ.get("RUN_DEADLINE_S"), "env_SYS_BACKEND": os.environ.get("SYS_BACKEND"), "env_THINK_BUDGET": os.environ.get("THINK_BUDGET"), "runner": RUN}
t0 = time.time(); procs = {}; end = {}
def _waiter(i, p):          # each request is timed by its own thread
    p.wait(); end.setdefault(i, time.time())
for a in A["arrivals"]:
    now = time.time() - t0
    if a["t"] > now: time.sleep(a["t"] - now)
    out = fname(a)
    procs[a["idx"]] = (a, time.time(), subprocess.Popen(RUN + [a["bench"], a["case_id"], out], stdout=open(out + ".log", "w"),
                                                       stderr=subprocess.STDOUT, start_new_session=True))
    threading.Thread(target=_waiter, args=(a["idx"], procs[a["idx"]][2]), daemon=True).start()
# GLOBAL_CUTOFF_S: SIGTERM to the process group -> rt_run.py kills its whole tree incl. sandbox containers; SIGKILL after 20 s
CUT = float(os.environ.get("GLOBAL_CUTOFF_S") or 0)
PRC = float(os.environ.get("PER_REQ_CUTOFF_S") or 0)   # per-request cutoff (s after the request's own arrival)
assert PRC == 0 or PRC >= float(A["window"]), f"PER_REQ_CUTOFF_S {PRC} must be >= the arrival window {A['window']}"
limit = CUT if CUT > 0 else A["window"] + cap
cut = set(); cut_at = {}; killed_at = {}
while len(end) < len(procs) and time.time() - t0 < limit:
    if PRC > 0:   # per-request cutoff: SIGTERM the request's process group at arrival + PRC; SIGKILL if still alive 20 s later
        now = time.time()
        for i, (a, ts, p) in procs.items():
            if i in end: continue
            if i in cut:
                if now - killed_at[i] >= 20:
                    try: os.killpg(p.pid, signal.SIGKILL)
                    except Exception: pass
                    killed_at[i] = float("inf")
                continue
            if now - ts >= PRC:
                cut.add(i); cut_at[i] = round(now - t0, 2); killed_at[i] = now
                try: os.killpg(p.pid, signal.SIGTERM)
                except Exception: pass
    time.sleep(0.5)
for i, (a, ts, p) in procs.items():
    if i not in end:
        cut.add(i)
        try: os.killpg(p.pid, signal.SIGTERM if CUT > 0 else signal.SIGKILL)
        except Exception: pass
if CUT > 0 and cut:
    tk = time.time()
    while time.time() - tk < 20 and any(i not in end for i in cut): time.sleep(0.5)
    for i in cut:
        try: os.killpg(procs[i][2].pid, signal.SIGKILL)
        except Exception: pass
meta["global_cutoff_s"] = CUT or None; meta["t_cutoff_abs"] = (t0 + CUT) if CUT > 0 else None
meta["per_request_cutoff_s"] = PRC or None; meta["t0_abs"] = t0
def pf(f):  # effective PAR_FANOUT recorded by rt_run.py in the output meta
    try: return json.load(open(f)).get("meta", {}).get("par_fanout")
    except Exception: return None
def status(f):
    try: d = json.load(open(f)); return str(d.get("status") or ("completed" if (d.get("answer_text") or "").strip() else "empty"))[:80]
    except Exception: return "no_output"
rows = [{"idx": i, "bench": a["bench"], "case_id": a["case_id"], "t_arrival": round(ts - t0, 2),
         "jct": round(end[i] - ts, 2) if (i in end and i not in cut) else None, "finished": i in end and i not in cut, "cut": i in cut, "cut_at": cut_at.get(i),   # cut_at = s after replay start
         "status": status(fname(a)), "par_fanout": pf(fname(a))}
        for i, (a, ts, p) in sorted(procs.items())]
meta.update(rows=rows, wall_total=round(time.time() - t0, 1))
json.dump(meta, open(f"{outd}/_replay.json", "w"), indent=1)
print(sysname, "finished", sum(r["finished"] for r in rows), "/", len(rows), "wall", meta["wall_total"],
      dict(collections.Counter(r["status"].split(":")[0] for r in rows)))
