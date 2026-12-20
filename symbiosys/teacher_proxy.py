#!/usr/bin/env python3
"""Local OpenAI-compatible proxy in front of the teacher model (Claude Opus 5.5 through the Anthropic API).

The Stage I and Stage II learners send OpenAI-style chat-completion requests to
    http://127.0.0.1:<port>/job/<tag>/v1/chat/completions
and this proxy forwards them with the official `anthropic` SDK (credentials: ANTHROPIC_API_KEY, or a profile from
`ant auth login`). Request mapping (forced by the model API):
  - temperature / top_p / top_k / seed / penalties / n: dropped (Opus 5.5 rejects sampling parameters);
  - thinking: adaptive (cannot be disabled on Opus 5.5); effort = SYMBIOSYS_TEACHER_EFFORT (default "high");
    thinking text is not returned;
  - max_tokens / max_completion_tokens: passed through (default 32000, capped at 64000);
  - system/developer messages -> the system prompt; no assistant prefill (a trailing assistant turn gets "Continue.");
  - stream=true is answered as SSE built from the final message.
Every call is appended to SYMBIOSYS_TEACHER_LOG (jsonl: t, caller=<tag>, latency, input/output tokens, stop_reason, error).
SYMBIOSYS_TEACHER_CALL_CAP > 0 refuses calls beyond that many successful ones (HTTP 429).
usage: python3 teacher_proxy.py [--host 127.0.0.1] [--port 8340]"""
import argparse, json, os, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = os.environ.get("SYMBIOSYS_TEACHER_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("SYMBIOSYS_TEACHER_EFFORT", "high")
DEF_MAX = int(os.environ.get("SYMBIOSYS_TEACHER_DEFAULT_MAX_TOKENS", "32000"))
LOG = os.environ.get("SYMBIOSYS_TEACHER_LOG", os.path.join(os.environ.get("SYMBIOSYS_WORK", "work"), "logs", "teacher_calls.jsonl"))
CAP = int(os.environ.get("SYMBIOSYS_TEACHER_CALL_CAP", "0"))
DROPPED = ("temperature", "top_p", "top_k", "seed", "presence_penalty", "frequency_penalty", "logit_bias", "n")
_lock = threading.Lock(); _n_ok = 0; CLIENT = None


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else str(content)


def convert(msgs):
    system, out = [], []
    for m in msgs:
        r, t = m.get("role"), text_of(m.get("content"))
        if r in ("system", "developer"):
            system.append(t); continue
        r = "assistant" if r == "assistant" else "user"
        if out and out[-1]["role"] == r:
            out[-1]["content"] += "\n\n" + t
        else:
            out.append({"role": r, "content": t})
    if not out or out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": "(continue)"})
    if out[-1]["role"] == "assistant":
        out.append({"role": "user", "content": "Continue."})
    return "\n\n".join(system), out


def log(rec):
    os.makedirs(os.path.dirname(os.path.abspath(LOG)), exist_ok=True)
    with _lock, open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def call(body, caller):
    global _n_ok
    if CAP and _n_ok >= CAP:
        return 429, {"error": {"message": f"SYMBIOSYS_TEACHER_CALL_CAP={CAP} reached", "type": "rate_limit"}}
    system, msgs = convert(body.get("messages", []))
    mt = min(int(body.get("max_completion_tokens") or body.get("max_tokens") or DEF_MAX), 64000)
    kw = dict(model=MODEL, max_tokens=mt, messages=msgs, thinking={"type": "adaptive"}, output_config={"effort": EFFORT})
    if system:
        kw["system"] = system
    t0 = time.time(); rec = {"t": t0, "caller": caller, "model": MODEL, "max_tokens": mt, "effort": EFFORT,
                             "dropped": [k for k in DROPPED if k in body]}
    try:
        with CLIENT.messages.stream(**kw) as s:
            msg = s.get_final_message()
    except Exception as e:
        code = getattr(e, "status_code", None) or 502
        rec.update(lat=time.time() - t0, err=f"{type(e).__name__}: {str(e)[:300]}"); log(rec)
        return code, {"error": {"message": str(e)[:500], "type": type(e).__name__}}
    txt = "".join(b.text for b in msg.content if b.type == "text")
    rec.update(lat=time.time() - t0, inp=msg.usage.input_tokens, out=msg.usage.output_tokens, stop=msg.stop_reason, err=None)
    log(rec)
    with _lock:
        _n_ok += 1
    fin = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "content_filter"}.get(msg.stop_reason, "stop")
    return 200, {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion", "created": int(t0), "model": MODEL,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": fin}],
                 "usage": {"prompt_tokens": msg.usage.input_tokens, "completion_tokens": msg.usage.output_tokens,
                           "total_tokens": msg.usage.input_tokens + msg.usage.output_tokens}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._send(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "anthropic"}]})
        return self._send(200, {"ok": True, "model": MODEL, "effort": EFFORT, "calls_ok": _n_ok})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        tag = self.path.split("/")[2] if self.path.startswith("/job/") else self.headers.get("X-Caller", "default")
        code, resp = call(body, tag)
        if code != 200 or not body.get("stream"):
            return self._send(code, resp)
        c = resp["choices"][0]; base = {k: resp[k] for k in ("id", "created", "model")}; base["object"] = "chat.completion.chunk"
        ev = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": c["message"]["content"]}, "finish_reason": None}]),
              dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": c["finish_reason"]}], usage=resp["usage"])]
        if (body.get("stream_options") or {}).get("include_usage"):
            ev.append(dict(base, choices=[], usage=resp["usage"]))
        data = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in ev) + b"data: [DONE]\n\n"
        self._send(200, data, "text/event-stream")


def main():
    global CLIENT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=int(os.environ.get("PORT_TEACHER", 8340)))
    a = ap.parse_args()
    import anthropic
    CLIENT = anthropic.Anthropic(max_retries=4, timeout=1800)
    print(f"teacher_proxy {MODEL} effort={EFFORT} on {a.host}:{a.port} log={LOG}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
