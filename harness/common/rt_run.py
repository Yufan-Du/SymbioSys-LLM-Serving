#!/usr/bin/env python3
"""Uniform per-case wrapper used by the SymbioSys per-task wrappers (symbiosys/*/run_*.sh).
usage (first lines of a run_one.sh):  exec python3 rt_run.py <system_family> <run_one.sh> <bench> <case> <out> [extra...]
 * RUN_DEADLINE_S (env): optional per-case wall deadline, identical for every system. Default UNSET = no per-case kill (the replay
   client enforces the 900 s per-request limit uniformly). When set and exceeded, the whole process tree of the case is killed
   (SIGTERM, 10 s grace, SIGKILL; the tree is walked via /proc, so the replay client's process group is unchanged) and, if the
   system wrote no output, a stub {"status": "error:deadline"} is written. rc 124.
 * PAR_FANOUT: default 1 (family "aflow", the AFlow operator runtime used by the SymbioSys executor).
   An explicit PAR_FANOUT in the caller's env is honoured.
 * After the case, appends to out["meta"]: par_fanout, par_fanout_applies, scenario_md5, shim_md5 (+ staleness check of the running
   shim processes), backend, think_budget, run_deadline_s, client timeout/retry rule (uniform_client.py), rt_wrapper version.
The inner run_one.sh is re-entered with RT_INNER=1 and is otherwise unchanged."""
import hashlib, json, os, re, signal, subprocess, sys, time

VERSION = "rt1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); import sys_backend as _SB   # meta only
FAM, SCRIPT, ARGS = sys.argv[1], sys.argv[2], sys.argv[3:]
BENCH = ARGS[0] if ARGS else ""
OUT = os.path.realpath(ARGS[2]) if len(ARGS) > 2 else None
PAR_DEFAULT = {"aflow": "1"}
PAR_APPLIES = {"aflow": {"hotpotqa", "bcp", "mbpp_pro", "math"}}

env = dict(os.environ, RT_INNER="1")
env.setdefault("PAR_FANOUT", PAR_DEFAULT.get(FAM, "0"))
dl = os.environ.get("RUN_DEADLINE_S") or None
dl = float(dl) if dl else None


def tree(root):
    """all descendant pids of root (via /proc), deepest first"""
    kids = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            st = open(f"/proc/{p}/stat").read(); pp = int(st[st.rfind(")") + 2:].split()[1])
        except Exception: continue
        kids.setdefault(pp, []).append(int(p))
    out, todo = [], [root]
    while todo:
        x = todo.pop()
        for c in kids.get(x, []): out.append(c); todo.append(c)
    return out[::-1] + [root]


def alive(p):
    try:
        st = open(f"/proc/{p}/stat").read(); return st[st.rfind(")") + 2] not in "ZX"
    except Exception: return False


def kill_tree(root):
    pids = tree(root)
    for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 0)):
        for p in pids:
            try: os.kill(p, sig)
            except Exception: pass
        t = time.time()
        while wait and time.time() - t < wait and any(alive(p) for p in pids): time.sleep(0.5)
        pids = tree(root) if alive(root) else [p for p in pids if alive(p)]


p = subprocess.Popen([SCRIPT] + ARGS, env=env)
signal.signal(signal.SIGTERM, lambda s, f: (kill_tree(p.pid), sys.exit(143)))
deadline_hit = False
try:
    rc = p.wait(timeout=dl)
except subprocess.TimeoutExpired:
    deadline_hit = True; kill_tree(p.pid); p.wait(); rc = 124


def md5s(s): return hashlib.md5(s.encode()).hexdigest() if s is not None else None
def fmd5(f):
    try: return hashlib.md5(open(f, "rb").read()).hexdigest()
    except Exception: return None


def scenario_text():
    if "AFLOW_SCENARIO_PROMPT" in os.environ: return os.environ["AFLOW_SCENARIO_PROMPT"].strip() or None
    try:
        m = re.search(r'AFLOW_SCENARIO_PROMPT-(.*?)\}"', open(f"{ROOT}/symbiosys/scenario.sh").read()); return m.group(1).strip() if m else None
    except Exception: return None


def shim_info():
    f = f"{ROOT}/serving/shims/chat_shim.py"; mt = os.path.getmtime(f) if os.path.exists(f) else None
    hz = os.sysconf("SC_CLK_TCK"); boot = float([l for l in open("/proc/stat") if l.startswith("btime")][0].split()[1])
    procs = []
    for q in os.listdir("/proc"):
        if not q.isdigit(): continue
        try:
            cl = open(f"/proc/{q}/cmdline", "rb").read().split(b"\0")
            if not any(c.endswith(b"chat_shim.py") for c in cl): continue
            st = open(f"/proc/{q}/stat").read(); start = boot + int(st[st.rfind(")") + 2:].split()[19]) / hz
            procs.append({"pid": int(q), "start": round(start, 1), "ports": [c.decode().split("=")[0] for c in cl if b"=http" in c]})
        except Exception: pass
    return {"shim_md5": fmd5(f), "shim_file_mtime": mt, "shim_procs": procs,
            "shim_stale": any(x["start"] < mt for x in procs) if mt else None}


if OUT:
    try:
        d = json.load(open(OUT)) if os.path.exists(OUT) else None
    except Exception:
        d = None
    if d is None and deadline_hit:
        d = {"bench": BENCH, "case_id": ARGS[1], "status": "error:deadline", "answer_text": "", "calls": [], "n_llm_calls": 0}
    if isinstance(d, dict):
        sc = scenario_text(); be = os.environ.get("SYS_BACKEND") or "fixed"
        rt = {"rt_wrapper": VERSION, "par_fanout": env["PAR_FANOUT"], "par_fanout_applies": BENCH in PAR_APPLIES.get(FAM, set()),
              "scenario_md5": md5s(sc), "backend": be,
              "backend_url": f"http://127.0.0.1:{_SB.SETS[_SB.think_budget()]['L']}/v1" if be == "fixed" else None,
              "think_budget": _SB.think_budget(),
              "run_deadline_s": dl, "deadline_hit": deadline_hit, "rc": rc,
              "llm_client_timeout_s": 7200, "llm_client_timeout_retries": 0, "llm_client_connect_retries": 1}
        rt.update(shim_info())
        if not isinstance(d.get("meta"), dict): d["meta"] = {}
        d["meta"].update(rt)
        tmp = OUT + ".rt_tmp"; json.dump(d, open(tmp, "w"), indent=2, ensure_ascii=False); os.replace(tmp, OUT)
sys.exit(rc)
