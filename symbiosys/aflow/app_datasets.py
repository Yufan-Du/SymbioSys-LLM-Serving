"""Task loaders and scorers for the tool-using applications as AFlow datasets (NBTravelPlanner, NBFanOutQA, NBBCP):
the SymbioSys executor uses their task builders (tp_input, foqa_py/FOQA_TASK, sys_py/BCP_TASK).
  TravelPlanner: input = query (mode "tools"); score = official checker via the score service (TP_SCORE_URL, bench/tp/tp_score_server.py).
  FanOutQA:      input = question; score = official answer_in_text, computed in the FanOutQA venv (FOQA_PYTHON).
Items are referenced by id only (bench/splits/<split>/<app>.txt)."""
import os as _os
ROOT = _os.environ.get("SYMBIOSYS_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
WORK = _os.environ.get("SYMBIOSYS_WORK", _os.path.join(ROOT, "work"))
import asyncio, json, os, re, subprocess, urllib.request
from typing import Callable, List, Tuple
from benchmarks.benchmark import BaseBenchmark

TP_DS = f"{WORK}/upstream/MASFly/dataset/travelplanner"
TP_SCORE_URL = os.environ.get("TP_SCORE_URL", "http://127.0.0.1:8097")
FOQA = f"{ROOT}/bench/foqa"
FOQA_PY = os.environ.get("FOQA_PYTHON", f"{WORK}/venvs/fanoutqa/bin/python")
_TP_DATA = {}


def tp_item(case):
    """case 't<i>' = official train[i] (offline item), '<i>' or 'v<i>' = official validation[i] (eval)."""
    case = str(case)
    split, idx = ("train", int(case[1:])) if case.startswith("t") else ("validation", int(case.lstrip("v")))
    if split not in _TP_DATA:
        _TP_DATA[split] = json.load(open(f"{TP_DS}/{split}/travelplanner_{split}_dataset.json"))
    return _TP_DATA[split][idx]


def tp_planner_instruction():
    src = open(f"{WORK}/upstream/TravelPlanner/agents/prompts.py").read()
    return re.search(r'PLANNER_INSTRUCTION = """(.*?)"""', src, re.S).group(1)


def tp_mode():
    m = os.environ.get("AFLOW_TP_MODE", "tools")
    assert m in ("tools", "sole"), f"AFLOW_TP_MODE must be tools|sole, got {m}"
    return m


def tp_input(case):
    it = tp_item(case)
    if tp_mode() == "sole":
        return tp_planner_instruction().replace("{text}", it["reference_information"]).replace("{query}", it["query"]), it
    return it["query"], it


def tp_render_plan(annotated_plan):
    """the annotated (reference) plan of an offline item rendered in the official plan text format, for AFlow's log ('right_answer')."""
    try:
        days = eval(annotated_plan)[1]
    except Exception:
        return str(annotated_plan)[:3000]
    f = [("current_city", "Current City"), ("transportation", "Transportation"), ("breakfast", "Breakfast"), ("attraction", "Attraction"),
         ("lunch", "Lunch"), ("dinner", "Dinner"), ("accommodation", "Accommodation")]
    return "\n\n".join(f"Day {d.get('days')}:\n" + "\n".join(f"{n}: {d.get(k, '-')}" for k, n in f) for d in days)


def tp_score(case, text):
    req = urllib.request.Request(TP_SCORE_URL + "/score", json.dumps({"case": str(case), "text": text or ""}).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())


def foqa_py(code, *args):
    r = subprocess.run([FOQA_PY, "-c", code, *args], capture_output=True, text=True, timeout=900, cwd=FOQA)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


FOQA_TASK = "import sys,json; sys.path.insert(0,'%s'); from get_task import get_task; print(json.dumps(get_task(sys.argv[1])))" % FOQA
FOQA_SCORE = ("import sys,json; sys.path.insert(0,'%s'); from foqa_common import score, DEV; s=score(sys.argv[1], open(sys.argv[2]).read()); "
              "s['gold']=DEV[sys.argv[1]]['answer']; print(json.dumps(s, default=str))") % FOQA


class NBBenchmark(BaseBenchmark):
    BENCH = None

    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)

    async def load_data(self, specific_indices: List[int] = None) -> List[dict]:
        ids = open(self.file_path).read().split()
        data = [{"id": i} for i in ids]
        return [data[i] for i in specific_indices if i < len(data)] if specific_indices is not None else data

    async def _run_graph(self, graph, inp):
        async def attempts():
            for _ in range(5):
                try:
                    return await graph(inp)
                except Exception:
                    await asyncio.sleep(1)
            return "", 0.0
        try:
            return await asyncio.wait_for(attempts(), int(os.environ.get("ITEM_DEADLINE_S", "1800")))
        except asyncio.TimeoutError:
            return "", 0.0

    def calculate_score(self, expected_output, prediction):
        raise NotImplementedError

    def get_result_columns(self) -> List[str]:
        return ["id", "input", "prediction", "eval_detail", "score", "cost"]


class NBTravelPlanner(NBBenchmark):
    BENCH = "tp"

    async def evaluate_problem(self, problem: dict, graph: Callable) -> Tuple:
        iid = problem["id"]
        inp, it = tp_input(iid)
        pred, cost = await self._run_graph(graph, inp)
        pred = pred if isinstance(pred, str) else str(pred or "")
        r = await asyncio.to_thread(tp_score, iid, pred)
        score = float(r.get("score") or 0.0)
        detail = {"final_pass": r.get("final"), "micro": r.get("micro"), "delivered": r.get("delivered"), "failed_constraints": r.get("failed")}
        if not r.get("final"):
            self.log_mismatch(it["query"], tp_render_plan(it["annotated_plan"])[:4000], pred[:4000], 0)
        return str(iid), inp[:500], pred, json.dumps(detail, default=str)[:2000], score, cost


class NBFanOutQA(NBBenchmark):
    BENCH = "foqa"

    async def evaluate_problem(self, problem: dict, graph: Callable) -> Tuple:
        iid = problem["id"]
        from importlib import import_module
        op = import_module(f"workspace.{self.name}.workflows.template.operator")
        op.NB_CASE.set(str(iid))
        t = await asyncio.to_thread(foqa_py, FOQA_TASK, str(iid))
        inp = t["user"]
        pred, cost = await self._run_graph(graph, inp)
        pred = pred if isinstance(pred, str) else str(pred or "")
        f = os.path.join(os.path.abspath(self.log_path), f"ans_{iid}_{os.getpid()}_{id(problem)}.txt")
        open(f, "w").write(pred)
        r = await asyncio.to_thread(foqa_py, FOQA_SCORE, str(iid), f)
        os.remove(f)
        score = float(r["loose"])
        if not r["strict"]:
            self.log_mismatch(t["question"], json.dumps(r.get("gold"), default=str)[:3000], pred[:4000], round(score, 3))
        return str(iid), inp[:500], pred, json.dumps({"loose": r["loose"], "strict": r["strict"], "missing": r.get("missing")}, default=str)[:2000], score, cost


BCP_EV = f"{ROOT}/bench/bcp"
BCP_TASK = "import sys,json; sys.path.insert(0,'%s'); from get_task import get_task; t=get_task(sys.argv[1]); print(json.dumps({'user': t['user'], 'question': t['question']}))" % BCP_EV
BCP_SCORE = ("import sys,json; sys.path.insert(0,'%s'); from eval_case import eval_case; from get_task import gt; r=eval_case(sys.argv[1], open(sys.argv[2]).read()); "
             "r['gold']=gt()[str(sys.argv[1])]['answer']; print(json.dumps(r, default=str))") % BCP_EV


def sys_py(code, *args):
    r = subprocess.run([os.environ.get("PYTHON", "python3"), "-c", code, *args], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


class NBBCP(NBBenchmark):
    BENCH = "bcp"

    async def evaluate_problem(self, problem: dict, graph: Callable) -> Tuple:
        iid = str(problem["id"])
        t = await asyncio.to_thread(sys_py, BCP_TASK, iid)
        inp = t["user"]
        pred, cost = await self._run_graph(graph, inp)
        pred = pred if isinstance(pred, str) else str(pred or "")
        f = os.path.join(os.path.abspath(self.log_path), f"ans_{iid}_{os.getpid()}_{id(problem)}.txt")
        open(f, "w").write(pred)
        r = await asyncio.to_thread(sys_py, BCP_SCORE, iid, f)
        os.remove(f)
        score = float(r.get("score") or 0.0)
        if score < 1.0:
            self.log_mismatch(t["question"], str(r.get("gold")), pred[:4000], 0)
        return iid, inp[:500], pred, json.dumps({"pass": r.get("pass"), "judge": (r.get("detail") or {}).get("judge_parsed")}, default=str)[:2000], score, cost
