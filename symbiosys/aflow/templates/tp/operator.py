import ast
import random
import sys
import traceback
from collections import Counter
from typing import Dict, List, Tuple, Optional

from tenacity import retry, stop_after_attempt, wait_fixed

from scripts.formatter import BaseFormatter, FormatError, XmlFormatter, CodeFormatter, TextFormatter
from workspace.NBTravelPlanner.workflows.template.operator_an import *
from workspace.NBTravelPlanner.workflows.template.op_prompt import *
from scripts.async_llm import AsyncLLM
from scripts.logs import logger
import re


from scripts.operators import Operator


class Custom(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "Custom"):
        super().__init__(llm, name)

    async def __call__(self, input, instruction):
        prompt = instruction + input
        response = await self._fill_node(GenerateOp, prompt, mode="single_fill")
        return response
    
class AnswerGenerate(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "AnswerGenerate"):
        super().__init__(llm, name)

    async def __call__(self, input: str, mode: str = None) -> Tuple[str, str]:
        prompt = ANSWER_GENERATION_PROMPT.format(input=input)
        response = await self._fill_node(AnswerGenerateOp, prompt, mode="xml_fill")
        return response

class ScEnsemble(Operator):
    """
    Paper: Self-Consistency Improves Chain of Thought Reasoning in Language Models
    Link: https://arxiv.org/abs/2203.11171
    Paper: Universal Self-Consistency for Large Language Model Generation
    Link: https://arxiv.org/abs/2311.17311
    """

    def __init__(self, llm: AsyncLLM, name: str = "ScEnsemble"):
        super().__init__(llm, name)

    async def __call__(self, solutions: List[str]):
        answer_mapping = {}
        solution_text = ""
        for index, solution in enumerate(solutions):
            answer_mapping[chr(65 + index)] = index
            solution_text += f"{chr(65 + index)}: \n{str(solution)}\n\n\n"

        prompt = SC_ENSEMBLE_PROMPT.format(solutions=solution_text)
        response = await self._fill_node(ScEnsembleOp, prompt, mode="xml_fill")

        answer = response.get("solution_letter", "")
        answer = answer.strip().upper()

        return {"response": solutions[answer_mapping[answer]]}

# ---------------------------------------------------------------------------------------------------------------------------------
# Tool operators for benches whose official setting needs tools (an adaptation; AFlow's released
# operators have no tool calls). Both are DETERMINISTIC (no LLM call): they execute the SAME tool services that every other system
# under test uses, and return the observations as text, so a workflow can call them from Python (also concurrently via
# asyncio.gather) and pass the results to LLM operators. Appended to this template only for the NB* datasets.
import os as _nb_os, json as _nb_json, re as _nb_re, asyncio as _nb_asyncio, contextvars as _nb_cv
import urllib.request as _nb_ur, urllib.parse as _nb_up

NB_CASE = _nb_cv.ContextVar("nb_case_id", default=None)   # set per item by the benchmark / run_case (FanOutQA qid for /q/<qid>/)
TP_TOOLS_URL = _nb_os.environ.get("TP_TOOLS_URL", "http://127.0.0.1:8096")
FOQA_TOOLS_URL = _nb_os.environ.get("FOQA_TOOLS_URL", "http://127.0.0.1:8095")
_TP_ACTION = _nb_re.compile(r"\b(FlightSearch|AccommodationSearch|RestaurantSearch|AttractionSearch|GoogleDistanceMatrix|CitySearch)\[([^\[\]\n]+)\]")


def _nb_post(url, obj, timeout=120):
    req = _nb_ur.Request(url, _nb_json.dumps(obj).encode(), {"Content-Type": "application/json"})
    return _nb_json.loads(_nb_ur.urlopen(req, timeout=timeout).read())


def _nb_get(url, timeout=120):
    return _nb_ur.urlopen(url, timeout=timeout).read().decode()


class TravelTools(Operator):
    """TravelPlanner sandbox tools (official tools/*/apis.py over the official database, executed exactly as in the official
    ReAct agent's step(): same argument validation and observation text; service bench/tp/tp_tools_server.py).
    Input: text containing one or more actions in the official syntax (one per line is typical); every action found is
    executed (duplicates once), concurrently. Output: {'response': '<action>:\\n<observation>' blocks in input order}."""

    def __init__(self, llm: AsyncLLM, name: str = "TravelTools"):
        super().__init__(llm, name)

    async def __call__(self, actions):
        text = "\n".join(map(str, actions)) if isinstance(actions, (list, tuple)) else str(actions or "")
        acts = list(dict.fromkeys(f"{m.group(1)}[{m.group(2).strip()}]" for m in _TP_ACTION.finditer(text)))
        if not acts:
            return {"response": "No valid action found. Use e.g. FlightSearch[Departure City, Destination City, YYYY-MM-DD], "
                                "AccommodationSearch[City], RestaurantSearch[City], AttractionSearch[City], "
                                "GoogleDistanceMatrix[Origin, Destination, self-driving|taxi], CitySearch[State]."}

        async def one(a):
            try:
                r = await _nb_asyncio.to_thread(_nb_post, TP_TOOLS_URL + "/act", {"action": a})
                return f"{a}:\n{r['observation']}"
            except Exception as e:
                return f"{a}:\nTool error: {type(e).__name__}"
        outs = await _nb_asyncio.gather(*[one(a) for a in acts])
        return {"response": "\n\n".join(outs)}


class WikiSearch(Operator):
    """FanOutQA offline Wikipedia (official epoch ZIM 2023-09 via kiwix-serve; the shared tool service bench/foqa/foqa_tools.py
    that every system uses). One call = search (exact-title page first, then full-text results, k=5) + read of the best result
    (long pages: lead + fragments most relevant to the case's question, the service's rule for all systems).
    Output: {'response': page text of the best result + the list of the other results (title, docid, snippet)}."""

    def __init__(self, llm: AsyncLLM, name: str = "WikiSearch"):
        super().__init__(llm, name)

    async def __call__(self, query: str):
        q = " ".join(str(query or "").split())
        if not q:
            return {"response": "Empty query."}
        cid = NB_CASE.get()
        base = FOQA_TOOLS_URL + (f"/q/{_nb_up.quote(str(cid), safe='')}" if cid else "")

        def run():
            hits = _nb_json.loads(_nb_get(base + "/search?" + _nb_up.urlencode({"q": q, "k": 5})))
            if not hits:
                return f"No results for '{q}'."
            try:
                page = _nb_get(base + "/doc?" + _nb_up.urlencode({"id": hits[0]["docid"]}))
            except Exception:
                page = "This page does not exist."
            others = "\n".join(f"- {h['title']} (docid: {h['docid']}): {h.get('snippet', '')[:200]}" for h in hits[1:])
            return f"{page}\n\nOther results for '{q}':\n{others or '(none)'}"
        try:
            return {"response": await _nb_asyncio.to_thread(run)}
        except Exception as e:
            return {"response": f"Search error: {type(e).__name__}"}


BCP_SEARCH_URL = _nb_os.environ.get("AFLOW_BCP_RETRIEVER", "http://127.0.0.1:8091")


class BCPSearch(Operator):
    """BrowseComp-Plus official `search` tool (the shared service :8091 = official FaissSearcher, Qwen3-Embedding-8B; same output as
    the official MCP search tool: top k=5 hits with docid, score and a 512-token snippet). Output: {'response': JSON list of hits}."""

    def __init__(self, llm: AsyncLLM, name: str = "BCPSearch"):
        super().__init__(llm, name)

    async def __call__(self, query: str):
        q = " ".join(str(query or "").split())
        if not q:
            return {"response": "[]"}
        try:
            hits = await _nb_asyncio.to_thread(lambda: _nb_json.loads(_nb_get(BCP_SEARCH_URL + "/search?" + _nb_up.urlencode({"q": q, "k": 5}))))
            return {"response": _nb_json.dumps([{"docid": h["docid"], "score": h.get("score"), "snippet": h.get("snippet", "")} for h in hits], ensure_ascii=False, indent=1)}
        except Exception as e:
            return {"response": f"Search error: {type(e).__name__}"}


class BCPGetDocument(Operator):
    """BrowseComp-Plus official `get_document` tool (shared service :8091 /doc): full text of a document by docid."""

    def __init__(self, llm: AsyncLLM, name: str = "BCPGetDocument"):
        super().__init__(llm, name)

    async def __call__(self, docid: str):
        d = str(docid or "").strip().strip("[]'\" ")
        try:
            r = await _nb_asyncio.to_thread(lambda: _nb_json.loads(_nb_get(BCP_SEARCH_URL + "/doc?" + _nb_up.urlencode({"id": d}))))
            return {"response": _nb_json.dumps({"docid": r.get("docid", d), "text": r.get("text", "")}, ensure_ascii=False)}
        except Exception as e:
            return {"response": f"Document error: {type(e).__name__} (docid {d})"}
