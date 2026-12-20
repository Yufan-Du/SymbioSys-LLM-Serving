#!/usr/bin/env python3
"""Controlled background load on ONE model pool through its elastic gateway (S/M/L gateway ports, the same path the evaluation requests
take via the think-off shims), with a calibration mode. Stdlib only.
Prompts are SYNTHETIC: seeded pseudo-word filler (no benchmark text), unique per request (no prefix-cache shortcut), ~--prompt-words words;
outputs --max-tokens with ignore_eos, so each request is a steady decode stream.
  hold  : keep --conc requests in flight on --pool until --stop-file exists or --duration elapses; samples gateway /status every 5 s to --log.
  calib : ramp --levels (in-flight) on --pool, --step-s each; per level = mean gateway lat_ratio over the last --sample-s seconds (1 Hz
          /status samples) + an independent probe (short fixed prompt via the pool's think-off shim, s per output token vs an idle probe
          taken first). Stops early when a level's lat_ratio >= --stop-at (keep clear of the autoscaler's wake rule, or turn the
          autoscaler off for the calibration as calibrate_background.sh does). Prints a CALIB_SUMMARY line with the interpolated concurrency
          for --target. Workers end gracefully (in-flight requests finish).
usage: background_loadgen.py hold  --pool S --conc 12 --log out.jsonl [--stop-file f] [--duration s]
       background_loadgen.py calib --pool S [--levels 4,8,12,16,24,32] [--step-s 35] [--sample-s 15] [--target 2.5] [--stop-at 2.9] --log out.jsonl
Never touches other processes."""
import argparse, json, os, random, statistics, sys, threading, time, urllib.request
E = os.environ.get
GW = {"S": int(E("PORT_GW_S", 8321)), "M": int(E("PORT_GW_M", 8322)), "L": int(E("PORT_GW_L", 8323))}          # gateway ports per pool
SHIM0 = {"S": int(E("PORT_SHIM_S", 8611)), "M": int(E("PORT_SHIM_M", 8612)), "L": int(E("PORT_SHIM_L", 8613))}  # think-off shims -> the same gateways
CTRL = f"http://127.0.0.1:{E('PORT_GW_CONTROL', 8370)}/status"
_ROOT = E("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = E("GATEWAY_CONFIG") or os.path.join(_ROOT, "serving", "configs", "gateway.json")
PROBE = "Write a clear 300-word explanation of how the merge sort algorithm works, including its time complexity."

def post(port, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def status():
    try:
        st = json.loads(urllib.request.urlopen(CTRL, timeout=4).read())
        return {m: {"gw_inflight": sum(r["gw_inflight"] or 0 for r in p["replicas"]), "running": sum(r["running"] or 0 for r in p["replicas"]),
                    "waiting": sum(r["waiting"] or 0 for r in p["replicas"]), "lat_ratio": p["signals"].get("lat_ratio"),
                    "lat_s_per_tok": p["signals"].get("lat_s_per_tok"), "n_lat": p["signals"].get("n_lat"),
                    "states": {r["name"]: r["state"] for r in p["replicas"]}} for m, p in st["pools"].items()}
    except Exception as e:
        return {"_err": repr(e)[:120]}

SYL = ["ka", "to", "ri", "ne", "mo", "su", "la", "vi", "do", "pe", "ga", "zu", "fi", "ho", "ye", "bra", "sten", "qui", "lor", "mex"]
def synth_prompt(rnd, words):
    filler = " ".join("".join(rnd.choice(SYL) for _ in range(rnd.randint(1, 4))) for _ in range(words))
    return ("Background text (synthetic, meaningless): " + filler + "\n\nTask: continue writing in the same style for as long as you can.")

class Load:
    def __init__(self, pool, max_tokens, words, timeout):
        self.pool, self.max_tokens, self.words, self.timeout = pool, max_tokens, words, timeout
        self.stop = False; self.lock = threading.Lock(); self.done = 0; self.err = 0; self.lat = []; self.threads = []
    def worker(self, i):
        rnd = random.Random(1000 + i); time.sleep(rnd.uniform(0, 3))          # staggered start: no phase-locked prefill bursts
        while not self.stop:
            t = time.time()
            try:
                post(GW[self.pool], {"model": self.pool, "messages": [{"role": "user", "content": synth_prompt(rnd, self.words)}],
                                     "max_tokens": self.max_tokens, "temperature": 0.7, "ignore_eos": True,
                                     "chat_template_kwargs": {"enable_thinking": False}}, self.timeout)
                with self.lock: self.done += 1; self.lat.append(time.time() - t)
            except Exception:
                with self.lock: self.err += 1
                time.sleep(1)
    def set_conc(self, n):
        while len(self.threads) < n:
            th = threading.Thread(target=self.worker, args=(len(self.threads),), daemon=True); th.start(); self.threads.append(th)
    def finish(self, grace=90):
        self.stop = True; t = time.time()
        for th in self.threads:
            th.join(max(0.1, grace - (time.time() - t)))

def probe(pool, n=3, max_tokens=512):
    out = []
    for _ in range(n):
        t = time.time()
        try:
            r = post(SHIM0[pool], {"model": pool, "messages": [{"role": "user", "content": PROBE}], "temperature": 0, "max_tokens": max_tokens,
                                   "chat_template_kwargs": {"enable_thinking": False}}, 600)
            out.append((time.time() - t) / max(1, r["usage"]["completion_tokens"]))
        except Exception as e:
            print("probe error", repr(e)[:100], file=sys.stderr)
    return statistics.median(out) if out else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["hold", "calib"]); ap.add_argument("--pool", required=True, choices=list(GW))
    ap.add_argument("--conc", type=int, default=8); ap.add_argument("--duration", type=float, default=1e9); ap.add_argument("--stop-file")
    ap.add_argument("--log", required=True); ap.add_argument("--max-tokens", type=int, default=1024); ap.add_argument("--prompt-words", type=int, default=600)
    ap.add_argument("--levels", default="4,8,12,16,24,32"); ap.add_argument("--step-s", type=float, default=35); ap.add_argument("--sample-s", type=float, default=15)
    ap.add_argument("--target", type=float, default=2.5); ap.add_argument("--stop-at", type=float, default=2.9); ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args()
    idle_ref = json.load(open(CFG))["autoscaler"]["models"][a.pool].get("idle_s_per_tok")
    log = open(a.log, "a"); L = Load(a.pool, a.max_tokens, a.prompt_words, a.timeout)
    def rec(**kw):
        d = {"t": round(time.time(), 2), "pool": a.pool, "mode": a.mode, "done": L.done, "err": L.err, "conc": len(L.threads), "gw": status(), **kw}
        log.write(json.dumps(d) + "\n"); log.flush(); return d
    if a.mode == "hold":
        rec(event="start", gateway_idle_s_per_tok=idle_ref); L.set_conc(a.conc); t0 = time.time()
        while time.time() - t0 < a.duration and not (a.stop_file and os.path.exists(a.stop_file)):
            time.sleep(5); d = rec(); g = d["gw"].get(a.pool, {})
            print(f"+{time.time() - t0:5.0f}s conc {len(L.threads)} done {L.done} err {L.err} gw_inflight {g.get('gw_inflight')} lat_ratio {g.get('lat_ratio')} states {g.get('states')}", flush=True)
        L.finish(); rec(event="stop"); return
    # ---- calib
    print(f"[calib {a.pool}] gateway idle_s_per_tok={idle_ref}; idle probe via shim :{SHIM0[a.pool]} ...", flush=True)
    idle_spt = probe(a.pool); rec(event="idle_probe", probe_s_per_tok=idle_spt)
    print(f"[calib {a.pool}] idle probe s/tok = {idle_spt}", flush=True)
    rows = []; t_start = time.time(); aborted = None
    for lv in [int(x) for x in a.levels.split(",")]:
        L.set_conc(lv); t0 = time.time(); samples = []
        while time.time() - t0 < a.step_s:
            time.sleep(1); d = rec(level=lv); g = d["gw"].get(a.pool, {})
            if time.time() - t0 >= a.step_s - a.sample_s and g.get("lat_ratio") is not None: samples.append(g["lat_ratio"])
        if aborted:
            print(f"[calib {a.pool}] ABORT at conc {lv}: {aborted}", flush=True); L.finish(grace=30); rec(event="aborted", reason=aborted, level=lv, partial_samples=samples)
            break
        pr = probe(a.pool, n=2); g = status().get(a.pool, {})
        row = {"conc": lv, "lat_ratio_mean": round(statistics.mean(samples), 3) if samples else None, "lat_ratio_n": len(samples),
               "probe_s_per_tok": pr, "probe_ratio": round(pr / idle_spt, 3) if (pr and idle_spt) else None,
               "gw_inflight": g.get("gw_inflight"), "running": g.get("running"), "waiting": g.get("waiting"), "states": g.get("states"), "done": L.done, "err": L.err}
        rows.append(row); rec(event="level_done", **row)
        print(f"[calib {a.pool}] conc {lv:3d}: lat_ratio {row['lat_ratio_mean']} (n={len(samples)}) probe_ratio {row['probe_ratio']} inflight {row['gw_inflight']} run/wait {row['running']}/{row['waiting']} states {row['states']}", flush=True)
        if row["lat_ratio_mean"] is not None and row["lat_ratio_mean"] >= a.stop_at:
            print(f"[calib {a.pool}] stop: lat_ratio >= {a.stop_at}", flush=True); break
    L.finish()
    # interpolate the concurrency for the target ratio (gateway lat_ratio; the probe ratio is reported beside it)
    pts = [(r["conc"], r["lat_ratio_mean"]) for r in rows if r["lat_ratio_mean"] is not None]
    rec_conc = None
    for (c0, r0), (c1, r1) in zip(pts, pts[1:]):
        if r0 <= a.target <= r1 and r1 > r0:
            rec_conc = round(c0 + (a.target - r0) * (c1 - c0) / (r1 - r0), 1); break
    if rec_conc is None and pts:
        rec_conc = ("below_range(>%d)" % pts[-1][0]) if pts[-1][1] < a.target else ("above_range(<%d)" % pts[0][0])
    summ = {"pool": a.pool, "aborted": aborted, "idle_s_per_tok_gateway": idle_ref, "idle_probe_s_per_tok": idle_spt, "levels": rows, "target": a.target,
            "recommended_conc": rec_conc, "wall_s": round(time.time() - t_start, 1), "max_tokens": a.max_tokens, "prompt_words": a.prompt_words}
    rec(event="calib_done", summary=summ); print("CALIB_SUMMARY " + json.dumps(summ), flush=True)
    # wait until the pool's gateway in-flight is back to 0 so the stack is left idle
    for _ in range(120):
        g = status().get(a.pool, {})
        if g.get("gw_inflight") == 0 and g.get("running") == 0: break
        time.sleep(1)
    print(f"[calib {a.pool}] pool idle again: {status().get(a.pool)}", flush=True)

if __name__ == "__main__":
    main()
