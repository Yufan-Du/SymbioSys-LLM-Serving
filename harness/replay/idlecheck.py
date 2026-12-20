#!/usr/bin/env python3
"""Exit 0 iff the serving stack is idle: no replay.py / rt_run.py / background_loadgen.py process, every elastic replica asleep,
running + waiting = 0 on every gateway pool. Prints the evidence as one JSON line. Used before every replay (idle cluster start)."""
import json, os, sys, urllib.request
me = os.getpid(); busy = []
for p in os.listdir("/proc"):
    if not p.isdigit() or int(p) == me: continue
    try: a = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
    except Exception: continue
    if a and a[0].rsplit(b"/", 1)[-1] in (b"grep", b"ugrep", b"rg"): continue   # a grep naming these scripts is not a running one
    if any(x.endswith(b"replay/replay.py") or x.endswith(b"rt_run.py") or x.endswith(b"background_loadgen.py") for x in a):
        busy.append((p, b" ".join(a)[:80].decode("utf-8", "ignore")))
ctrl = f"http://127.0.0.1:{os.environ.get('PORT_GW_CONTROL', '8370')}/status"
st = json.loads(urllib.request.urlopen(ctrl, timeout=5).read())
el = {r["name"]: r["state"] for m in st["pools"].values() for r in m["replicas"] if r["elastic"]}
run = {m: sum((r["running"] or 0) + (r["waiting"] or 0) for r in p["replicas"]) for m, p in st["pools"].items()}
ok = not busy and all(v == "ASLEEP" for v in el.values()) and all(v == 0 for v in run.values())
print(json.dumps({"busy": [str(b) for b in busy][:5], "elastic": el, "load": run, "IDLE": ok})); sys.exit(0 if ok else 1)
