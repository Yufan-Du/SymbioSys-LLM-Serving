#!/usr/bin/env python
"""Chat-completions shim that reproduces the BrowseComp-Plus documented model server
(`vllm serve ... --reasoning-parser ...` WITHOUT --enable-auto-tool-choice, docs/qwen.md) on top of our running vLLM
servers, which were launched WITH `--enable-auto-tool-choice --tool-call-parser qwen3_coder`.

Why: the official Qwen-Agent client (qwen_client.py) does text-based ("nous") function calling: it puts the tool schema
in the system prompt and parses <tool_call>{json}</tool_call> out of the assistant text itself. On our servers the
qwen3_coder engine-based tool parser runs on every chat response (even with no `tools`/tool_choice=none), fails to parse
the JSON-style call as qwen3_coder XML and DROPS the <tool_call> block from `content` -> the agent never sees a tool call.

What it does (no change to prompt or sampling):
  POST /v1/chat/completions  -> backend POST /tokenize (same chat template, add_generation_prompt, chat_template_kwargs)
                             -> backend POST /v1/completions with those prompt token ids and the request's sampling params
                             -> split "<reasoning></think><content>" exactly like vLLM's qwen3 reasoning parser
                                (incl. <tool_call> as implicit reasoning end)
                             -> return an OpenAI chat.completion (or SSE chunks if stream=True; content is sent after the
                                completion finishes, so TTFT is not meaningful through the shim), with usage.
  anything else (GET /v1/models, /metrics, /health, ...) -> transparent proxy to the backend.
One process, several listening ports: --map 8611=http://127.0.0.1:8321@0 --map 8612=...

TRUNCATED-REASONING HANDLING (identical for every system served through these shims):
  * at most ONE re-issue per request, never a byte-identical resend: when an attempt ends with finish_reason == "stop",
    EMPTY content and no tool call (e.g. the whole answer written inside an unterminated reasoning block) and was not
    already thinking-off, it is re-issued once with chat_template_kwargs.enable_thinking=false; that attempt is returned
    whatever it is. The fallback log records the trigger ("length" | "stop_empty").
  * capped reasoning is never discarded: when a generation hits its length cap INSIDE reasoning (no </think> yet), the
    shim continues the SAME raw completion: prompt tokens + the generated token ids + Qwen's documented early-stop text
    EARLY_STOP = "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>\n\n"
    and generates the answer (max 4096 new tokens, clamped to the context). A cap hit AFTER reasoning closed (answer
    truncated by the client's max_tokens) or with thinking off is returned as is.
  THINKING BUDGET B (uniform Pareto knob, per listening port: --map PORT=URL@B): with thinking on, attempt 1 runs with
  max_tokens = min(client max_tokens, B); if it ends inside reasoning, reasoning is force-closed with the same
  EARLY_STOP text and the answer is generated as above; if reasoning had already closed but B cut the answer, the
  answer is continued (no inserted text) up to the client's max_tokens. Default B=32768. All experiments in the paper use
  B=0 (ports 8611-8614): thinking forced off, i.e. chat_template_kwargs.enable_thinking=false on every request.
  usage: prompt_tokens = the original prompt, completion_tokens = all generated tokens (the inserted text is not
  counted); per-attempt raw usage in "shim_attempts". Responses carry "shim_continue": "cap_in_reasoning" |
  "budget_answer" | null and "shim_budget": B; every continuation is logged to --fallback-log.
  Responses carry "shim_fallback": true. Each fallback is logged as one JSON line to --fallback-log (with the port).
  Disable with --no-fallback. Streaming clients get the same result (the shim always buffers the whole completion).
"""
import argparse, asyncio, json, time, uuid
import aiohttp
from aiohttp import web

SAMPLING_KEYS = ["max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k", "min_p", "seed", "stop",
                 "stop_token_ids", "n", "presence_penalty", "frequency_penalty", "repetition_penalty", "logit_bias",
                 "ignore_eos", "min_tokens", "skip_special_tokens", "spaces_between_special_tokens", "priority"]
END_THINK = "</think>"
EARLY_STOP = "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>\n\n"
CONT_MAX_NEW = 4096
DEFAULT_BUDGET = 32768


TOOL_START = "<tool_call>"


def split_reasoning(text, prompt_opened_think):
    # vLLM qwen3 reasoning parser semantics (vllm 0.31 vllm/parser/qwen3.py:130-143): reasoning ends at the first
    # </think> OR at the first <tool_call> while still in reasoning ("implicit reasoning end"); in the latter case
    # the "<tool_call>..." text is content (otherwise a completion that opens a tool call without closing </think>
    # comes back reasoning-only with empty content). Model-agnostic, applies to every model behind the shim.
    if not prompt_opened_think and "<think>" in text:
        text = text.split("<think>", 1)[1]
        prompt_opened_think = True
    if prompt_opened_think:
        ie, it = text.find(END_THINK), text.find(TOOL_START)
        if it != -1 and (ie == -1 or it < ie):
            r, c = text[:it], text[it:]
            return (r or None), (c or None)
    if END_THINK in text:
        r, c = text.split(END_THINK, 1)
        return (r or None), (c or None)
    if prompt_opened_think:
        return (text or None), None
    return None, (text or None)


def length_no_toolcall(choices):
    # fallback trigger = our llm(): finish_reason == "length" and no tool call (regardless of visible text).
    # The shim never parses tool calls (clients do text function calling), so "tool call" = a <tool_call> block in content.
    return bool(choices) and all(f == "length" and "<tool_call>" not in (c or "") for _, _, c, f in choices)


def stop_empty_no_toolcall(choices):
    # finish_reason == "stop" with empty visible content and no tool call (model-agnostic)
    return bool(choices) and all(f == "stop" and not (c or "").strip() and "<tool_call>" not in (c or "")
                                 for _, _, c, f in choices)


def fallback_trigger(choices, thinking_off_already):
    # the "length" case is handled by continuation inside complete(); only stop_empty re-issues (thinking off)
    if not thinking_off_already and stop_empty_no_toolcall(choices):
        return "stop_empty"
    return None


def make_app(backend, sess_holder, port=None, fallback=True, fallback_log=None, budget=DEFAULT_BUDGET):
    cache = {}

    def log_rec(rec):
        if fallback_log:
            with open(fallback_log, "a") as fh:
                fh.write(json.dumps(rec) + "\n")

    async def ctx_len(sess, model):
        if "ctx" not in cache:
            async with sess.get(backend + "/v1/models") as r:
                d = await r.json()
            cache["ctx"] = int(next((m.get("max_model_len") for m in d.get("data", []) if m.get("max_model_len")), 131072))
        return cache["ctx"]

    async def stop_ids(sess, model):
        if "stop" not in cache:
            async with sess.post(backend + "/tokenize", json={"model": model, "prompt": EARLY_STOP, "add_special_tokens": False}) as r:
                cache["stop"] = (await r.json())["tokens"]
        return cache["stop"]

    async def complete(sess, body, model):
        """one chat request -> (status_error_response | None, choices, usage, info)"""
        tk = {"model": model, "messages": body["messages"], "add_generation_prompt": True}
        for k in ("chat_template_kwargs", "tools", "add_special_tokens", "continue_final_message"):
            if k in body and body[k] is not None:
                tk[k] = body[k]
        async with sess.post(backend + "/tokenize", json=tk) as r:
            if r.status != 200:
                return web.Response(status=r.status, body=await r.read(), content_type="application/json"), None, None, None
            toks = (await r.json())["tokens"]
        async with sess.post(backend + "/detokenize", json={"model": model, "tokens": toks[-8:]}) as r:
            tail = (await r.json()).get("prompt", "")
        opened = tail.rstrip().endswith("<think>")
        comp = {"model": model, "prompt": toks}
        for k in SAMPLING_KEYS:
            if k in body and body[k] is not None:
                comp[k] = body[k]
        if "max_completion_tokens" in comp:
            comp["max_tokens"] = comp.pop("max_completion_tokens")
        client_max = comp.get("max_tokens")
        if opened and budget and (client_max is None or client_max > budget):
            comp["max_tokens"] = budget                      # thinking budget B (reasoning tokens until </think>)
        comp["return_token_ids"] = True
        async with sess.post(backend + "/v1/completions", json=comp) as r:
            if r.status != 200:
                return web.Response(status=r.status, body=await r.read(), content_type="application/json"), None, None, None
            out = await r.json()
        usage = out.get("usage")
        info = {"continue": None, "attempts": [usage]}
        chs = out["choices"]
        if len(chs) == 1 and chs[0].get("finish_reason") == "length" and chs[0].get("token_ids") is not None:
            ch = chs[0]
            text1, ids1 = ch["text"], ch["token_ids"]
            r1, c1 = split_reasoning(text1, opened)
            inside = c1 is None and (opened or "<think>" in text1)
            capped_by_budget = comp["max_tokens"] != client_max
            kind = "cap_in_reasoning" if inside else ("budget_answer" if capped_by_budget else None)
            if kind:
                ctx = await ctx_len(sess, model)
                ins = await stop_ids(sess, model) if inside else []
                prompt2 = toks + ids1 + ins
                room = ctx - len(prompt2)
                mx = min(CONT_MAX_NEW, room) if inside else \
                    min((client_max - len(ids1)) if client_max is not None else room, room)
                if mx > 0:
                    comp2 = {**comp, "prompt": prompt2, "max_tokens": mx}
                    async with sess.post(backend + "/v1/completions", json=comp2) as r:
                        ok2 = r.status == 200
                        out2 = await r.json() if ok2 else None
                    rec = {"ts": time.time(), "port": port, "model": model, "trigger": kind, "budget": budget,
                           "client_max": client_max, "attempt1_tokens": len(ids1), "cont_max": mx, "cont_ok": ok2}
                    if ok2:
                        c2 = out2["choices"][0]
                        full = text1 + (EARLY_STOP if inside else "") + c2["text"]
                        rr, cc = split_reasoning(full, opened)
                        u2 = out2.get("usage") or {}
                        gen = (usage or {}).get("completion_tokens", len(ids1)) + (u2.get("completion_tokens") or 0)
                        usage = {"prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": gen,
                                 "total_tokens": ((usage or {}).get("prompt_tokens") or 0) + gen}
                        info = {"continue": kind, "attempts": info["attempts"] + [u2]}
                        rec.update(cont_tokens=u2.get("completion_tokens"), cont_finish=c2.get("finish_reason"),
                                   content_chars=len(cc or ""))
                        log_rec(rec)
                        return None, [(ch["index"], rr, cc, c2.get("finish_reason"))], usage, info
                    log_rec(rec)
        choices = []
        for ch in chs:
            reasoning, content = split_reasoning(ch["text"], opened)
            choices.append((ch["index"], reasoning, content, ch.get("finish_reason")))
        return None, choices, usage, info

    async def chat(req):
        body = await req.json()
        if budget == 0:   # think-off port set: thinking forced off for every request (uniform knob)
            body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}), "enable_thinking": False}
        sess = sess_holder[0]
        model = body.get("model")
        err, choices, usage, info = await complete(sess, body, model)
        if err is not None:
            return err
        used_fallback = False
        ckw0 = body.get("chat_template_kwargs") or {}
        n_fb = 0
        # after an attempt that hit max_tokens without a tool call, re-issue ONCE with enable_thinking=false; that
        # attempt's result is returned whatever it is.
        while fallback and n_fb < 1 and (trig := fallback_trigger(choices, ckw0.get("enable_thinking") is False)):
            b2 = dict(body)
            b2["chat_template_kwargs"] = {**ckw0, "enable_thinking": False}
            err2, ch2, us2, info2 = await complete(sess, b2, model)
            n_fb += 1
            rec = {"ts": time.time(), "port": port, "model": model, "attempt": n_fb + 1, "trigger": trig, "prev_usage": usage,
                   "fallback_ok": err2 is None, "fallback_usage": us2,
                   "fallback_finish": [f for _, _, _, f in ch2] if ch2 else None,
                   "fallback_content_chars": [len(c or "") for _, _, c, _ in ch2] if ch2 else None}
            log_rec(rec)
            if err2 is not None:
                break
            choices, used_fallback = ch2, True
            info = {"continue": info2.get("continue") if info2 else None, "attempts": info["attempts"] + (info2 or {}).get("attempts", [])}
            if usage and us2:
                usage = {k: (usage.get(k) or 0) + (us2.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            else:
                usage = us2 or usage
        cid = "chatcmpl-shim-" + uuid.uuid4().hex[:16]
        created = int(time.time())
        if not body.get("stream"):
            return web.json_response({"id": cid, "object": "chat.completion", "created": created, "model": model,
                "choices": [{"index": i, "message": {"role": "assistant", "content": c, "reasoning_content": rs,
                             "reasoning": rs, "tool_calls": []}, "finish_reason": f}
                            for i, rs, c, f in choices], "usage": usage, "shim_fallback": used_fallback,
                "shim_continue": info.get("continue"), "shim_budget": budget, "shim_attempts": info.get("attempts")})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(req)

        async def send(obj):
            await resp.write(("data: " + json.dumps(obj) + "\n\n").encode())
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model}
        if used_fallback:
            base["shim_fallback"] = True
        if info.get("continue"):
            base["shim_continue"] = info["continue"]
        for i, rs, c, f in choices:
            await send({**base, "choices": [{"index": i, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
            if rs:
                await send({**base, "choices": [{"index": i, "delta": {"reasoning_content": rs, "reasoning": rs}, "finish_reason": None}]})
            if c:
                await send({**base, "choices": [{"index": i, "delta": {"content": c}, "finish_reason": None}]})
            await send({**base, "choices": [{"index": i, "delta": {}, "finish_reason": f}]})
        so = body.get("stream_options") or {}
        if so.get("include_usage"):
            await send({**base, "choices": [], "usage": usage})
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def passthrough(req):
        sess = sess_holder[0]
        data = await req.read()
        hdrs = {k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length")}
        async with sess.request(req.method, backend + req.path_qs, data=data or None, headers=hdrs) as r:
            body = await r.read()
            return web.Response(status=r.status, body=body,
                                headers={"Content-Type": r.headers.get("Content-Type", "application/json")})

    app = web.Application(client_max_size=256 * 1024 ** 2)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_route("*", "/{tail:.*}", passthrough)
    return app


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", action="append", required=True, help="PORT=BACKEND_URL[@THINKING_BUDGET] (default budget 32768)")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--fallback-log", default=None)
    a = ap.parse_args()
    holder = [aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                    connector=aiohttp.TCPConnector(limit=0))]
    for m in a.map:
        port, backend = m.split("=", 1)
        bud = DEFAULT_BUDGET
        if "@" in backend:
            backend, bud = backend.rsplit("@", 1)
            bud = int(bud)
        runner = web.AppRunner(make_app(backend.rstrip("/"), holder, port=int(port), fallback=not a.no_fallback,
                                        fallback_log=a.fallback_log, budget=bud), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", int(port)).start()
        print("shim", port, "->", backend, "budget", bud, "fallback" if not a.no_fallback else "no-fallback", flush=True)
    await asyncio.Event().wait()

asyncio.run(main())
