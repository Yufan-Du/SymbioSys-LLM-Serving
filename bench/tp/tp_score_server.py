#!/usr/bin/env python3
"""Per-item TravelPlanner scorer used during offline learning (AFlow search, SymbioSys Stage I/II). Runs in the TravelPlanner venv.
Same evaluation chain as bench/tp/evaluate.py (identical for all systems):
  parser  = one LLM for all systems (Qwen3-32B 'judge' :8105, thinking off, temperature 0, max_tokens 4096) with the official
            TravelPlanner plan-to-JSON prompt (the upstream postprocess/parsing.py prefix),
            same request body and the same JSON extraction (regex [..], json.loads then ast.literal_eval);
  checker = official upstream evaluation/{commonsense,hard}_constraint.py evaluation(); hard constraints only when
            is_not_absent and is_valid_information_in_sandbox pass (official eval.py rule).
Per-item quantities (official definitions restricted to one item):
  final      = official final pass (all commonsense non-None True, and all hard non-None True)
  micro      = (commonsense True count + hard True count) / (8 + hard denominator), the per-item form of the official micro
               pass rates; hard denominator = 1 (valid_cost) + the item's applicable local constraints with the official
               level rule (medium: house rule/cuisine/room type; hard: + transportation). Not delivered / unparsable = 0.
  score      = micro  (search signal for offline learning; the binary final pass is ~0 on most items and gives no search signal)
API: GET /health ; POST /score {"case": "t<i>"|"<i>"|"v<i>", "text": <plan text>} -> {...}
     case "t<i>" = train[i] (offline learning), "<i>"/"v<i>" = validation[i]. Never exposed to workflows (only the benchmark calls it).
usage: tp_score_server.py [port=8097]"""
import os, sys, json, re, ast, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
EV = os.path.join(WORK, "upstream", "TravelPlanner", "evaluation"); os.chdir(EV)
sys.path.insert(0, EV); sys.path.append(os.path.abspath(os.path.join(EV, "..")))
from commonsense_constraint import evaluation as commonsense_eval
from hard_constraint import evaluation as hard_eval
DS = os.path.join(WORK, "upstream", "MASFly", "dataset", "travelplanner")
TRAIN = json.load(open(f"{DS}/train/travelplanner_train_dataset.json"))
VAL = json.load(open(f"{DS}/validation/travelplanner_validation_dataset.json"))
SRC = open(os.path.join(WORK, "upstream", "MASFly", "examples", "multi-agent-example", "travelplanner", "check_fixed", "eval.py")).read()
PREFIX = re.search(r'prefix = """(.*?)"""', SRC, re.S).group(1).replace("{{", "{").replace("}}", "}")   # = bench/tp/evaluate.py
PURL = os.environ.get("PARSER_URL", "http://127.0.0.1:8105/v1"); PMODEL = os.environ.get("PARSER_MODEL", "judge")
CS_KEYS = ['is_valid_information_in_current_city', 'is_valid_information_in_sandbox', 'is_reasonable_visiting_city', 'is_valid_restaurants',
           'is_valid_transportation', 'is_valid_attractions', 'is_valid_accommodation', 'is_not_absent']
HARD_KEYS = ['valid_cost', 'valid_room_rule', 'valid_cuisine', 'valid_room_type', 'valid_transportation']
CMAP = {'house rule': 'valid_room_rule', 'cuisine': 'valid_cuisine', 'room type': 'valid_room_type', 'transportation': 'valid_transportation'}


def parse(text):                                    # verbatim logic of tp_pilot/evaluate.py parse()
    if not text or not text.strip() or text.strip() == "NULL": return None, None
    body = {"model": PMODEL, "temperature": 0, "max_tokens": 4096,
            "messages": [{"role": "system", "content": "You are a helpful assistant."},
                         {"role": "user", "content": PREFIX + "Text:\n" + text + "\nJSON:\n"}],
            "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.urlopen(urllib.request.Request(PURL + "/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=900)
    out = json.loads(r.read())["choices"][0]["message"]["content"] or ""
    m = re.search(r"\[.*\]", out, re.S)
    if not m: return None, out
    for f in (json.loads, ast.literal_eval):
        try:
            p = f(m.group(0))
            if isinstance(p, list) and p and isinstance(p[0], dict): return p, out
        except Exception: pass
    return None, out


def query_data(case):
    case = str(case)
    qd = dict(TRAIN[int(case[1:])] if case.startswith("t") else VAL[int(case.lstrip("v"))])
    if type(qd['local_constraint']) == str: qd['local_constraint'] = eval(qd['local_constraint'])
    for k in ("days", "people_number", "visiting_city_number", "budget"):
        if isinstance(qd.get(k), str) and qd[k].strip().lstrip("-").isdigit(): qd[k] = int(qd[k])
    return qd


def score_plan(qd, plan):
    lvl = qd['level']
    hard_den = 1 + sum(1 for k, v in qd['local_constraint'].items() if v is not None and
                       ((lvl == 'hard') or (lvl == 'medium' and k in ('house rule', 'cuisine', 'room type'))))
    res = {"delivered": bool(plan), "final": False, "micro": 0.0, "cs_true": 0, "hard_true": 0, "hard_den": hard_den,
           "commonsense": None, "hard": None, "failed": []}
    if not plan:
        return res
    cs = commonsense_eval(qd, plan)
    hd = hard_eval(qd, plan) if cs and cs['is_not_absent'][0] and cs['is_valid_information_in_sandbox'][0] else None
    res["commonsense"] = {k: [v[0], v[1]] for k, v in cs.items()}
    res["hard"] = {k: [v[0], v[1]] for k, v in hd.items()} if hd else None
    res["cs_true"] = sum(1 for k in CS_KEYS if k in cs and cs[k][0] is True)
    res["hard_true"] = sum(1 for k in HARD_KEYS if hd and k in hd and hd[k][0] is True)
    c_ok = all(not (v[0] is not None and not v[0]) for v in cs.values())
    h_ok = hd is not None and all(not (v[0] is not None and v[0] == False) for v in hd.values())
    res["final"] = bool(c_ok and h_ok)
    res["micro"] = (res["cs_true"] + res["hard_true"]) / (8 + hard_den)
    res["failed"] = [f"{k}: {v[1]}" for k, v in cs.items() if v[0] is False] + \
                    ([f"{k}: {v[1]}" for k, v in hd.items() if v[0] is False] if hd else ["hard constraints not evaluated (absent info or not in sandbox)"])
    return res


def score(case, text):
    qd = query_data(case)
    plan, raw = parse(text)
    r = score_plan(qd, plan)
    r.update({"case": str(case), "score": r["micro"], "parsed_plan": plan, "parser_raw": raw, "parse_fail_on_nonempty": bool((text or "").strip()) and plan is None})
    return r


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj, default=str).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith("/health"): return self._send(200, {"ok": True, "n_train": len(TRAIN), "n_val": len(VAL), "parser": [PURL, PMODEL]})
        self._send(404, {})
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0); j = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path.startswith("/score"): return self._send(200, score(j["case"], j.get("text", "")))
            if self.path.startswith("/gold"):          # positive control: annotated plan of the case, no parser
                qd = query_data(j["case"]); src = TRAIN[int(str(j["case"])[1:])]
                return self._send(200, score_plan(qd, eval(src["annotated_plan"])[1]))
        except Exception as e:
            import traceback
            return self._send(500, {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]})
        self._send(404, {})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8097
    ThreadingHTTPServer.daemon_threads = True
    print(f"tp_score_server on 127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
