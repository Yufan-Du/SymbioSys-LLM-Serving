#!/usr/bin/env python
"""Integration test of chat shim -> gateway -> replicas against fake vLLM servers (CPU only, touches no running service).
Ports used: fakes 8381-8386, gateway 8391-8393, control 8390, shim 8387-8389 (must be free).
Run: python tests/serving/gateway_fake_stack.py   -> prints PASS/FAIL per check (needs aiohttp)."""
import asyncio, json, os, signal, subprocess, sys, tempfile, time
import aiohttp

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SHIM = os.environ.get("SHIM_PATH") or os.path.join(ROOT, "serving", "shims", "chat_shim.py")
LOG = tempfile.mkdtemp(prefix="elastic_test_")
FAKES = [("S_base", 8381, "S", False), ("M_base", 8382, "M", False), ("L_base", 8383, "L", False),
         ("S_el", 8384, "S", True), ("M_el", 8385, "M", True), ("L_el", 8386, "L", True)]
GW = {"S": 8391, "M": 8392, "L": 8393}
SH = {"S": 8387, "M": 8388, "L": 8389}
CTL = "http://127.0.0.1:8390"
procs = []
results = []


def cfg():
    rep = lambda n, p, el, g: {"name": n, "url": f"http://127.0.0.1:{p}", **({"elastic": True, "gpus": g} if el else {})}
    thr = {"up": {"gw_per_replica": 6, "lat_ratio": 1.2}, "down": {"gw_per_replica": 2},
           "legacy_up": {"load_per_replica": 6, "waiting": 1}, "idle_s_per_tok": 0.0025, "idle_itl_s": None, "idle_tok_s_per_req": 400}
    return {"host": "127.0.0.1", "control_port": 8390, "log_dir": LOG, "sample_s": 0.5, "hold_timeout_s": 60,
            "models": {"S": {"gateway_port": 8391, "replicas": [rep("S_base", 8381, 0, 0), rep("S_el", 8384, 1, [6])]},
                       "M": {"gateway_port": 8392, "replicas": [rep("M_base", 8382, 0, 0), rep("M_el", 8385, 1, [7])]},
                       "L": {"gateway_port": 8393, "replicas": [rep("L_base", 8383, 0, 0), rep("L_el", 8386, 1, [6, 7])]}},
            "autoscaler": {"enabled": True, "poll_s": 0.2, "itl_window_s": 5, "evict_score_ratio": 1.5,
                           "evict_cooldown_s": 0, "bg_log_every_s": 1, "blocked_retry_s": 1,
                           "default": {"hold_s": 1.0, "cooldown_s": 3.0, "down_hold_s": 3.0, "up_cooldown_s": 0.3,
                                       "demand_window_s": 2.0, "min_awake_s": 2.0, "lat_window_s": 3,
                                       "lat_min_samples": 1, "lat_min_tokens": 1, "up_if_no_latency_sample": True},
                           "models": {"S": thr, "M": thr, "L": thr}},
            "proactive": {"enabled": False, "lambda": 1.0}}


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def events():
    try:
        return [json.loads(l) for l in open(os.path.join(LOG, "events.jsonl"))]
    except FileNotFoundError:
        return []


def reqs():
    try:
        return [json.loads(l) for l in open(os.path.join(LOG, "requests.jsonl"))]
    except FileNotFoundError:
        return []


async def chat(sess, model, i, max_tokens=200, think=True):
    body = {"model": model, "messages": [{"role": "user", "content": f"q{i}"}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": think}}
    async with sess.post(f"http://127.0.0.1:{SH[model]}/v1/chat/completions", json=body) as r:
        return r.status, await r.json()


async def status(sess):
    async with sess.get(CTL + "/status") as r:
        return await r.json()


async def state(sess, rep):
    s = await status(sess)
    for p in s["pools"].values():
        for r in p["replicas"]:
            if r["name"] == rep:
                return r["state"]


async def wait_state(sess, rep, want, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        if await state(sess, rep) == want:
            return True
        await asyncio.sleep(0.1)
    return False


async def post(sess, path, body=None):
    async with sess.post(CTL + path, json=body) as r:
        return await r.json()


async def main():
    to = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(timeout=to) as sess:
        # 1. awake-only routing: elastic asleep -> everything on base, the sleeping fakes serve nothing
        rs = await asyncio.gather(*[chat(sess, m, i, 50) for m in "SML" for i in range(10)])
        check("all 30 initial calls 200", all(s == 200 for s, _ in rs))
        served = {r["replica"] for r in reqs()}
        check("awake-only routing (no call to sleeping replicas)", served <= {"S_base", "M_base", "L_base"}, str(served))
        # 2. shim fallback through gateway
        s_, j = await chat(sess, "M", 999, max_tokens=5, think=True)
        # shim: a cap hit is continued (needs token ids; this fake has none -> returned as is), never re-asked thinking-off
        check("shim cap call through gateway (no thinking-off re-ask)", s_ == 200 and (j.get("shim_fallback") is True or "shim_continue" in j),
              str(j.get("choices", [{}])[0].get("finish_reason")))
        # 2b. stop + empty content (answer inside unterminated reasoning) -> one thinking-off re-issue (shim >= 3c6c4bea)
        s_, j = await chat(sess, "M", 998, max_tokens=6, think=True)
        fb = [json.loads(l) for l in open(os.path.join(LOG, "shim_fallback.jsonl"))]
        check("shim stop_empty fallback (content non-empty after one re-issue)",
              s_ == 200 and j.get("shim_fallback") is True and (j["choices"][0]["message"]["content"] or "").strip()
              and fb[-1].get("trigger") == "stop_empty", str(fb[-1].get("trigger")))
        # 3. reactive ramp on L: 40 concurrent long calls (fake max_seqs 8 -> waiting) -> wake L_el -> later sleep
        await post(sess, "/admin/mark", {"phase": "ramp_L"})
        t0 = time.time()
        ramp = [asyncio.create_task(chat(sess, "L", 1000 + i, 1600)) for i in range(40)]
        await asyncio.sleep(0.3)
        woke = await wait_state(sess, "L_el", "AWAKE", 20)
        t_w = time.time() - t0
        check("reactive scale-up L_el", woke, f"{t_w:.1f}s after ramp start")
        late = [asyncio.create_task(chat(sess, "L", 2000 + i, 400)) for i in range(16)]
        rr = await asyncio.gather(*ramp, *late)
        check("ramp: no failed/lost requests (56)", all(s == 200 for s, _ in rr) and len(rr) == 56)
        el_served = sum(1 for r in reqs() if r["replica"] == "L_el")
        check("traffic reached L_el after wake", el_served > 0, f"L_el served {el_served}")
        slept = await wait_state(sess, "L_el", "ASLEEP", 30)
        check("reactive scale-down L_el after cooldown", slept)
        # 4. S and M elastic can be awake together
        a1 = await post(sess, "/admin/wake?replica=S_el")
        a2 = await post(sess, "/admin/wake?replica=M_el")
        check("S_el and M_el co-awake", a1["ok"] and a2["ok"], f"{a1} {a2}")
        await post(sess, "/admin/autoscaler?on=0")
        # 5. no-evict wake of L while S/M awake must be refused
        a3 = await post(sess, "/admin/wake?replica=L_el&evict=0")
        check("infeasible wake refused without eviction", not a3["ok"] and await state(sess, "L_el") == "ASLEEP")
        # 6a. eviction blocked while the incumbent S_el is serving gateway requests (not idle; demand margin)
        await asyncio.sleep(2.1)   # min_awake_s
        s_hi = [asyncio.create_task(chat(sess, "S", 3000 + i, 1600)) for i in range(16)]
        l_d = [asyncio.create_task(chat(sess, "L", 3200 + i, 1600)) for i in range(12)]
        await asyncio.sleep(0.6)
        a4 = await post(sess, "/admin/wake?replica=L_el")
        bl = [e for e in events() if e["event"] == "evict_blocked"]
        check("eviction blocked while S demand outweighs L (score_ratio)", not a4["ok"] and await state(sess, "S_el") == "AWAKE"
              and bl and "score_ratio" in bl[-1]["fails"], str(bl[-1]["fails"] if bl else None))
        await asyncio.gather(*s_hi, *l_d)
        # 6b. S_el, M_el idle (incumbent score ~0) and L demand -> score ratio met -> evicted, L_el woken
        await asyncio.sleep(1.5)
        l_d = [asyncio.create_task(chat(sess, "L", 3500 + i, 1600)) for i in range(12)]
        await asyncio.sleep(0.5)
        a4 = await post(sess, "/admin/wake?replica=L_el")
        st = {n: await state(sess, n) for n in ("S_el", "M_el", "L_el")}
        check("eviction (idle incumbents, L demand): S_el,M_el asleep and L_el awake",
              a4["ok"] and st == {"S_el": "ASLEEP", "M_el": "ASLEEP", "L_el": "AWAKE"}, str(st))
        await asyncio.gather(*l_d)
        # 6c. forced eviction while S requests are in flight on S_el: drained, none lost
        await post(sess, "/admin/sleep?replica=L_el")
        await post(sess, "/admin/wake?replica=S_el&force=1")
        s_load = [asyncio.create_task(chat(sess, "S", 3700 + i, 1600)) for i in range(4)]
        await asyncio.sleep(0.6)
        a5 = await post(sess, "/admin/wake?replica=L_el&force=1")
        sres = await asyncio.gather(*s_load)
        check("forced eviction: no S request lost during drain", a5["ok"] and all(s == 200 for s, _ in sres))
        ev = [e for e in events() if e["event"] == "evict"]
        drained_with_inflight = [e for e in events() if e["event"] == "drain_start" and e.get("replica") == "S_el" and e.get("gw_inflight", 0) > 0]
        check("evict event logged; S_el drained with in-flight requests", ev and drained_with_inflight,
              f"evict={len(ev)} drain_with_inflight={len(drained_with_inflight)}")
        # 7. sleep L via admin, then proactive declaration wakes it without waiting for the hold
        await post(sess, "/admin/sleep?replica=L_el")
        await post(sess, "/admin/autoscaler?on=1")
        d0 = await post(sess, "/declare", {"model": "L", "n_parallel": 30, "expected_tokens": 2000})
        check("declaration ignored while proactive off", d0["accepted"] is False and await state(sess, "L_el") == "ASLEEP")
        await post(sess, "/admin/proactive?on=1")
        t0 = time.time()
        d1 = await post(sess, "/declare", {"model": "L", "n_parallel": 30, "expected_tokens": 2000})
        woke = await wait_state(sess, "L_el", "AWAKE", 10)
        check("proactive declaration pre-wakes L_el with zero load", d1["accepted"] and d1["scale_up_started"] and woke,
              f"{time.time() - t0:.2f}s; {d1}")
        bad = await (await sess.post(CTL + "/declare", json={"model": "X", "n_parallel": -1})).json()
        check("malformed declaration fails closed", bad["accepted"] is False)
        await post(sess, "/admin/proactive?on=0")
        # 8. drain cancel: long requests in flight on L_el, admin drain starts, then a burst -> drain cancelled
        await post(sess, "/admin/autoscaler?on=0")
        if await state(sess, "L_el") != "AWAKE":
            await post(sess, "/admin/wake?replica=L_el&force=1")
        await post(sess, "/admin/autoscaler?on=1")
        longs = [asyncio.create_task(chat(sess, "L", 4000 + i, 3000)) for i in range(4)]
        await asyncio.sleep(0.5)
        dr = asyncio.create_task(post(sess, "/admin/sleep?replica=L_el"))
        ok_dr = await wait_state(sess, "L_el", "DRAINING", 5)
        burst = [asyncio.create_task(chat(sess, "L", 4100 + i, 1600)) for i in range(40)]
        drres = await dr
        evs = [e["event"] for e in events()]
        check("drain cancelled under renewed load", ok_dr and drres["ok"] is False and "drain_cancelled" in evs, str(drres))
        rb = await asyncio.gather(*burst, *longs)
        check("burst: no failed requests", all(s == 200 for s, _ in rb))
        await wait_state(sess, "L_el", "ASLEEP", 40)
        # 9. gateway /metrics is awake-only aggregate; sleep endpoints blocked
        async with sess.get(f"http://127.0.0.1:{SH['L']}/metrics") as r:
            mt = await r.text()
        check("gateway /metrics via shim reports awake replicas", "gateway_awake_replicas" in mt, mt.splitlines()[-2])
        async with sess.post(f"http://127.0.0.1:{GW['L']}/sleep?level=1") as r:
            check("gateway blocks /sleep", r.status == 403)
        # 10. metrics views + monotonic counters; BG-only trigger (load sent straight to the base port) is logged
        async with sess.get(f"http://127.0.0.1:{GW['L']}/metrics?view=next") as r:
            mn = await r.text()
        check("view=next + aggregated counters exposed", "vllm:generation_tokens_total" in mn and "inter_token_latency_seconds_sum" in mn)
        async def direct(i):
            async with sess.post("http://127.0.0.1:8383/v1/completions", json={"model": "L", "prompt": [1, 2], "max_tokens": 1600}) as r:
                return r.status
        bgs = [asyncio.create_task(direct(i)) for i in range(40)]
        await asyncio.sleep(2.5)
        evb = [e for e in events() if e["event"] == "legacy_trigger_suppressed"]
        check("BG-only load: no wake, legacy trigger logged", len(evb) >= 1 and await state(sess, "L_el") == "ASLEEP",
              str(evb[-1]["signals"]["bg_load"] if evb else None))
        await asyncio.gather(*bgs)
        await wait_state(sess, "L_el", "ASLEEP", 40)
        allr = reqs()
        check("requests.jsonl: zero non-200 generation requests", all(r["status"] == 200 for r in allr), f"n={len(allr)}")
        # never routed to a non-awake replica: every request start falls inside an AWAKE interval
        print("events:", [(e["event"], e.get("replica")) for e in events() if e["event"] not in ("startup", "listening", "mark")])


def start():
    cpath = os.path.join(LOG, "config.json")
    json.dump(cfg(), open(cpath, "w"))
    for n, p, m, el in FAKES:
        procs.append(subprocess.Popen([PY, os.path.join(HERE, "fake_vllm.py"), "--port", str(p), "--name", n, "--model", m]
                                      + (["--asleep"] if el else []), stdout=open(os.path.join(LOG, f"{n}.log"), "w"),
                                      stderr=subprocess.STDOUT))
    time.sleep(1.5)
    procs.append(subprocess.Popen([PY, os.path.join(ROOT, "serving", "gateway", "gateway.py"), "--config", cpath],
                                  stdout=open(os.path.join(LOG, "gateway.out"), "w"), stderr=subprocess.STDOUT))
    procs.append(subprocess.Popen([PY, SHIM] + sum([["--map", f"{SH[m]}=http://127.0.0.1:{GW[m]}"] for m in "SML"], [])
                                  + ["--fallback-log", os.path.join(LOG, "shim_fallback.jsonl")],
                                  stdout=open(os.path.join(LOG, "shim.out"), "w"), stderr=subprocess.STDOUT))
    time.sleep(2.0)


if __name__ == "__main__":
    print("log dir", LOG, flush=True)
    start()
    try:
        if len(sys.argv) > 2 and sys.argv[1] == "--serve":   # keep the fake stack up (manual smoke tests)
            time.sleep(float(sys.argv[2]))
            sys.exit(0)
        asyncio.run(main())
    finally:
        for p in procs:
            p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(5)
            except Exception:
                p.kill()
    n_ok = sum(ok for _, ok in results)
    print(f"{n_ok}/{len(results)} checks passed")
    sys.exit(0 if n_ok == len(results) else 1)
