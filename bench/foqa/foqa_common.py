"""Shared FanOutQA pieces used by the systems and the scorer: task text, an LLM client (large model via
harness/common/sys_backend.py), the tool client (foqa_tools.py service), call logging, official rule-based scoring."""
import json, os, sys, time, threading, urllib.request, urllib.parse
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
sys.path.insert(0, os.path.join(ROOT, "harness", "common"))
import sys_backend as SB
# fanoutqa/eval/__init__ builds an OpenAI judge engine at import (needs a key); load the rule-based scorer module file directly
import importlib.util as _iu, fanoutqa as _f
_sp = _iu.spec_from_file_location("foqa_eval_string", os.path.join(os.path.dirname(_f.__file__), "eval", "string.py"))
_m = _iu.module_from_spec(_sp); _sp.loader.exec_module(_m); answer_in_text = _m.answer_in_text
DEV = {q["id"]: q for q in json.load(open(os.path.join(WORK, "data", "fanoutqa", "fanout-final-dev.json")))}
TOOLS = os.environ.get("FOQA_TOOLS_URL", "http://127.0.0.1:8095")
LLM_URL = SB.fixed_url("http://127.0.0.1:8202/v1")      # large-model endpoint (thinking-off set when THINK_BUDGET=0)
# official open-book prompt wording (reference/run_openbook.py): list -> one per line; current date 11-20-2023
ANSWER_RULE = "If the answer is a list, output one item on each line. Current date: 11-20-2023."

def task_text(qid):
    return f"Answer the following question. {ANSWER_RULE}\n\n[Question]: {DEV[qid]['question']}"

class Rec:
    """per-case log of LLM and tool calls with wall-clock intervals"""
    def __init__(self): self.calls = []; self.lk = threading.Lock()
    def add(self, **kw):
        with self.lk: self.calls.append(kw)

def llm(rec, messages, role, max_tokens=4096, temperature=0.0):
    body = json.dumps({"model": "L", "messages": messages, "max_tokens": max_tokens, "temperature": temperature}).encode()
    t0 = time.time(); err = None
    for attempt in range(3):
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(LLM_URL + "/chat/completions", data=body,
                    headers={"Content-Type": "application/json"}), timeout=900).read())
            break
        except Exception as e:
            err = e; time.sleep(2 * (attempt + 1))
    else:
        rec.add(kind="llm", role=role, t0=t0, t1=time.time(), error=str(err)); return ""
    u = r.get("usage") or {}
    txt = r["choices"][0]["message"].get("content") or ""
    rec.add(kind="llm", role=role, t0=t0, t1=time.time(), tin=u.get("prompt_tokens"), tout=u.get("completion_tokens"),
            finish=r["choices"][0].get("finish_reason"))
    return txt

def tool(rec, qid, name, arg, role):
    t0 = time.time()
    if name == "search":
        url = f"{TOOLS}/q/{qid}/search?" + urllib.parse.urlencode({"q": arg, "k": 5})
    else:
        url = f"{TOOLS}/q/{qid}/doc?" + urllib.parse.urlencode({"id": arg})
    try:
        out = urllib.request.urlopen(url, timeout=120).read().decode()
        if name == "search":
            hits = json.loads(out)
            out = "\n".join(f"[{i+1}] docid: {h['docid']}\n    title: {h['title']}\n    snippet: {h['snippet']}" for i, h in enumerate(hits)) or "No results."
    except urllib.error.HTTPError as e:
        out = "This page does not exist." if e.code == 404 else f"Tool error {e.code}"
    except Exception as e:
        out = f"Tool error: {e}"
    rec.add(kind="tool", name=name, role=role, t0=t0, t1=time.time(), arg=arg[:200])
    return out

def max_concurrency(calls, kind=None):
    ev = []
    for c in calls:
        if kind and c["kind"] != kind: continue
        ev += [(c["t0"], 1), (c["t1"], -1)]
    cur = best = 0
    for _, d in sorted(ev, key=lambda x: (x[0], x[1])):
        cur += d; best = max(best, cur)
    return best

def score(qid, ans):
    r = answer_in_text(DEV[qid]["answer"], ans or "")
    return {"loose": r.score, "strict": bool(r.found), "missing": r.missing[:20]}

def finish(out, system, qid, ans, rec, T0, extra=None):
    calls = rec.calls
    r = {"system": system, "case_id": qid, "answer": ans, "nonempty": bool((ans or "").strip()), **score(qid, ans),
         "n_llm_calls": sum(c["kind"] == "llm" for c in calls), "n_tool_calls": sum(c["kind"] == "tool" for c in calls),
         "max_par_llm": max_concurrency(calls, "llm"), "max_par_tool": max_concurrency(calls, "tool"), "max_par_any": max_concurrency(calls),
         "tokens_in": sum(c.get("tin") or 0 for c in calls), "tokens_out": sum(c.get("tout") or 0 for c in calls),
         "wall_s": round(time.time() - T0, 1), "llm_url": LLM_URL, "think_budget": SB.think_budget(), "calls": calls, **(extra or {})}
    json.dump(r, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: r[k] for k in ("system", "case_id", "loose", "strict", "n_llm_calls", "n_tool_calls", "max_par_llm", "max_par_tool", "wall_s")}))
    return r
