"""One per-call LLM client transport rule for every system (openai-v1 clients):
  timeout = 7200 s per call (LLM_CLIENT_TIMEOUT_S), NO re-send after a timeout and no status-code retries (openai
  max_retries=0), and ONE retry of a failed TCP connect only (httpx transport retries=1: retries ConnectError /
  ConnectTimeout, i.e. the request never reached the server; never a read timeout or a reset after sending).
Usage: openai.OpenAI(..., **sync_kwargs()) / AsyncOpenAI(..., **async_kwargs(event_hooks=...)); LangChain ChatOpenAI takes
  timeout=, max_retries=, http_client= / http_async_client=."""
import os
TIMEOUT_S = float(os.environ.get("LLM_CLIENT_TIMEOUT_S", "7200"))
MAX_RETRIES = 0          # openai-level retries (timeouts, 408/409/429/5xx): none
CONNECT_RETRIES = 1      # transport-level: one retry of a failed connect


def _timeout():
    import httpx
    return httpx.Timeout(TIMEOUT_S, connect=60.0)


def sync_http_client(**kw):
    import httpx
    return httpx.Client(transport=httpx.HTTPTransport(retries=CONNECT_RETRIES), timeout=_timeout(), follow_redirects=True, **kw)


def async_http_client(**kw):
    import httpx
    return httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(retries=CONNECT_RETRIES), timeout=_timeout(), follow_redirects=True, **kw)


def sync_kwargs(**kw):
    return {"timeout": TIMEOUT_S, "max_retries": MAX_RETRIES, "http_client": sync_http_client(**kw)}


def async_kwargs(**kw):
    return {"timeout": TIMEOUT_S, "max_retries": MAX_RETRIES, "http_client": async_http_client(**kw)}
