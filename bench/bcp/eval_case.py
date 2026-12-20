#!/usr/bin/env python3
"""BrowseComp-Plus per-case grader = official BCP judge prompt and parser
(upstream scripts_evaluation/evaluate_run.py create_judge_prompt / parse_judge_response, loaded from the upstream checkout),
judge = Qwen3-32B served as model "judge" (BCP_JUDGE_URL, default http://127.0.0.1:8105/v1), non-thinking
(chat_template_kwargs.enable_thinking=False), temperature 0, max_tokens 2048. Empty answer -> wrong without a call.
CLI: python3 eval_case.py <query_id> <answer_file|->     Import: eval_case(qid, text) (sync) / eval_case_async(qid, text)"""
import json, os, sys, asyncio
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
W = os.path.join(WORK, "upstream")
# Load ONLY GRADER_TEMPLATE, create_judge_prompt and parse_judge_response from the official evaluate_run.py source
# (unmodified, via ast): importing the module itself pulls in vllm/numpy/tqdm, which other venvs lack.
import ast, re, typing
def _load_official():
    src = open(f"{W}/BrowseComp-Plus/scripts_evaluation/evaluate_run.py").read()
    keep = [n for n in ast.parse(src).body if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "GRADER_TEMPLATE" for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name in ("create_judge_prompt", "parse_judge_response"))]
    ns = {"re": re, "Dict": typing.Dict, "List": typing.List, "Optional": typing.Optional}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "evaluate_run.py", "exec"), ns)
    return ns["create_judge_prompt"], ns["parse_judge_response"]
create_judge_prompt, parse_judge_response = _load_official()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from get_task import gt
JUDGE_URL = os.environ.get("BCP_JUDGE_URL", "http://127.0.0.1:8105/v1")
def _req(qid, text):
    g = gt()[str(qid)]
    return dict(model="judge", temperature=0, max_tokens=2048,
                messages=[{"role": "user", "content": create_judge_prompt(g["query"], text, g["answer"])}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
def _out(qid, content):
    p = parse_judge_response(content or "")
    ok = bool(p.get("correct"))
    return {"pass": ok, "score": float(ok), "detail": {"bench": "bcp", "item_id": str(qid), "judge_parsed": {k: v for k, v in p.items() if k != "raw"} if isinstance(p, dict) else p, "judge_raw": (content or "")[:1500]}}
def eval_case(*args):
    if len(args) == 3: args = args[1:]
    qid, text = args
    if not (text or "").strip():
        return {"pass": False, "score": 0.0, "detail": {"bench": "bcp", "item_id": str(qid), "note": "empty answer"}}
    import urllib.request
    req = _req(qid, text); body = {k: v for k, v in req.items() if k != "extra_body"}; body.update(req["extra_body"])
    r = urllib.request.Request(JUDGE_URL + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(r, timeout=600).read())   # stdlib transport: same request body as the openai client sends
    return _out(qid, resp["choices"][0]["message"]["content"])
async def eval_case_async(qid, text):
    if not (text or "").strip():
        return {"pass": False, "score": 0.0, "detail": {"bench": "bcp", "item_id": str(qid), "note": "empty answer"}}
    from openai import AsyncOpenAI
    o = await AsyncOpenAI(base_url=JUDGE_URL, api_key="EMPTY", timeout=600).chat.completions.create(**_req(qid, text))
    return _out(qid, o.choices[0].message.content)
if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3: a = a[1:]
    txt = sys.stdin.read() if a[1] == "-" else open(a[1], encoding="utf-8", errors="replace").read()
    print(json.dumps(eval_case(a[0], txt)))
