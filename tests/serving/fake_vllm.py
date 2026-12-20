#!/usr/bin/env python
"""Fake vLLM for gateway tests (no GPU). Mimics the endpoints the shim+gateway use and the vLLM sleep-mode
semantics: a request arriving while asleep is silently QUEUED (no error, metrics show 0/0).
usage: fake_vllm.py --port P --name X [--tok-s 200] [--wake-s 1.5] [--sleep-s 1.0] [--asleep] [--max-seqs 8]
Generation latency = max_tokens / tok_s * (1 + running/8); requests above max-seqs wait (counted as waiting).
Output is a deterministic function of the prompt (so replica identity can be checked)."""
import argparse, asyncio, hashlib, json, time
from aiohttp import web

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--name", default="fake")
ap.add_argument("--model", default="S")
ap.add_argument("--tok-s", type=float, default=400)
ap.add_argument("--wake-s", type=float, default=1.5)
ap.add_argument("--sleep-s", type=float, default=1.0)
ap.add_argument("--asleep", action="store_true")
ap.add_argument("--max-seqs", type=int, default=8)
a = ap.parse_args()

st = {"sleeping": a.asleep, "running": 0, "waiting": 0, "itl_sum": 0.0, "itl_count": 0, "served": 0,
      "served_while_marked_asleep": 0}
awake_ev = asyncio.Event()
slots = None


async def gen(req):
    global slots
    b = await req.json()
    prompt = b.get("prompt") or json.dumps(b.get("messages"))
    mt = int(b.get("max_tokens") or 16)
    if st["sleeping"]:
        await awake_ev.wait()           # silent queueing while asleep
    st["waiting"] += 1
    async with slots:
        st["waiting"] -= 1
        st["running"] += 1
        try:
            dur = mt / a.tok_s * (1 + (st["running"] - 1) / 8)
            await asyncio.sleep(dur)
            st["itl_sum"] += dur
            st["itl_count"] += mt
        finally:
            st["running"] -= 1
    st["served"] += 1
    h = hashlib.md5(str(prompt).encode()).hexdigest()[:10]
    text = f"<think>reason-{h}</think>answer-{h}"
    if isinstance(prompt, list) and prompt and prompt[-1] == 1 and mt == 6:   # stop, answer inside unterminated reasoning
        text = f"<think>reason-{h} and the answer is {h} (no end of reasoning)"
    # truncated reasoning: thinking-on prompt (last token 1) with max_tokens<=5 -> finish "length" (exercises shim fallback)
    fin = "length" if (isinstance(prompt, list) and prompt and prompt[-1] == 1 and mt <= 5) else "stop"
    return web.json_response({"id": "x", "object": "text_completion", "model": a.model,
                              "choices": [{"index": 0, "text": text, "finish_reason": fin}],
                              "usage": {"prompt_tokens": 10, "completion_tokens": mt, "total_tokens": 10 + mt},
                              "served_by": a.name})


async def chat_direct(req):
    b = await req.json()
    r = await gen_inner(json.dumps(b.get("messages")), int(b.get("max_tokens") or 16))
    return web.json_response({"id": "x", "object": "chat.completion", "model": a.model, "choices": [
        {"index": 0, "message": {"role": "assistant", "content": r["text"].split("</think>")[1],
                                 "reasoning_content": r["text"].split("</think>")[0]}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": r["mt"], "total_tokens": 10 + r["mt"]}})


async def gen_inner(prompt, mt):
    if st["sleeping"]:
        await awake_ev.wait()
    st["waiting"] += 1
    async with slots:
        st["waiting"] -= 1
        st["running"] += 1
        try:
            await asyncio.sleep(mt / a.tok_s * (1 + (st["running"] - 1) / 8))
        finally:
            st["running"] -= 1
    st["served"] += 1
    h = hashlib.md5(str(prompt).encode()).hexdigest()[:10]
    return {"text": f"<think>reason-{h}</think>answer-{h}", "mt": mt}


async def tokenize(req):
    b = await req.json()
    s = json.dumps(b.get("messages")) + json.dumps(b.get("chat_template_kwargs"))
    think_off = (b.get("chat_template_kwargs") or {}).get("enable_thinking") is False
    return web.json_response({"tokens": [ord(c) % 1000 for c in s][:64] + [2 if think_off else 1], "count": 65})


async def detok(req):
    return web.json_response({"prompt": "assistant\n"})


async def metrics(req):
    run = 0 if st["sleeping"] else st["running"]
    wt = 0 if st["sleeping"] else st["waiting"]
    txt = (f'vllm:request_success_total{{engine="0",finished_reason="stop",model_name="{a.model}"}} {float(st["served"])}\n'
           f'vllm:num_requests_running{{engine="0",model_name="{a.model}"}} {float(run)}\n'
           f'vllm:num_requests_waiting{{engine="0",model_name="{a.model}"}} {float(wt)}\n'
           f'vllm:kv_cache_usage_perc{{engine="0",model_name="{a.model}"}} {run / max(a.max_seqs, 1)}\n'
           f'vllm:inter_token_latency_seconds_sum{{engine="0",model_name="{a.model}"}} {st["itl_sum"]}\n'
           f'vllm:inter_token_latency_seconds_count{{engine="0",model_name="{a.model}"}} {float(st["itl_count"])}\n')
    return web.Response(text=txt)


async def sleep(req):
    await asyncio.sleep(a.sleep_s)
    st["sleeping"] = True
    awake_ev.clear()
    return web.Response(text="")


async def wake(req):
    await asyncio.sleep(a.wake_s)
    st["sleeping"] = False
    awake_ev.set()
    return web.Response(text="")


async def is_sleeping(req):
    return web.json_response({"is_sleeping": st["sleeping"]})


async def models(req):
    return web.json_response({"object": "list", "data": [{"id": a.model, "object": "model"}]})


async def stats(req):
    return web.json_response(st)


async def health(req):   # the gateway requires one successful GET /health after every wake (as vLLM's /health)
    return web.Response(status=200)


async def main():
    global slots
    slots = asyncio.Semaphore(a.max_seqs)
    if not st["sleeping"]:
        awake_ev.set()
    app = web.Application()
    app.router.add_post("/v1/completions", gen)
    app.router.add_post("/tokenize", tokenize)
    app.router.add_post("/v1/chat/completions", chat_direct)
    app.router.add_post("/detokenize", detok)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/sleep", sleep)
    app.router.add_post("/wake_up", wake)
    app.router.add_get("/is_sleeping", is_sleeping)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/stats", stats)
    app.router.add_get("/health", health)
    r = web.AppRunner(app, access_log=None)
    await r.setup()
    await web.TCPSite(r, "127.0.0.1", a.port).start()
    print("fake", a.name, a.port, "asleep" if st["sleeping"] else "awake", flush=True)
    await asyncio.Event().wait()

asyncio.run(main())
