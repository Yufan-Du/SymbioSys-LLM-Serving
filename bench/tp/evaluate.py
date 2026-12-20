"""TravelPlanner evaluation shared by every system.
Parser: one LLM for all systems (default Qwen3-32B served as "judge", thinking off, temperature 0) with the official TravelPlanner
plan-to-JSON prompt (postprocess/parsing.py prefix).
Checker: the official evaluation/{commonsense,hard}_constraint.py of the upstream repo (@e52c87f).
Aggregation: a line-for-line port of the official eval.py eval_score(), with the micro denominators computed by the official count
logic for the evaluated subset (for all 45 train items this gives the official 360 / 105).
Library: parse(plan_text) -> (plan_list|None, raw); official_aggregate(query_data_list, plans) -> (summary, per_item).
Run with the TravelPlanner venv ($SYMBIOSYS_WORK/venvs/travelplanner). CLI: evaluate.py gold   (positive control on the 45 train plans)"""
import os, sys, json, re, ast, urllib.request, concurrent.futures as cf
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
UP = os.path.join(WORK, "upstream")
EV = os.path.join(UP, "TravelPlanner", "evaluation"); os.chdir(EV)
sys.path.insert(0, EV); sys.path.append(os.path.abspath(os.path.join(EV, "..")))
from commonsense_constraint import evaluation as commonsense_eval
from hard_constraint import evaluation as hard_eval
FULL = json.load(open(os.path.join(UP, "MASFly", "dataset", "travelplanner", "train", "travelplanner_train_dataset.json")))
SRC = open(os.path.join(UP, "MASFly", "examples", "multi-agent-example", "travelplanner", "check", "eval.py")).read()
PREFIX = re.search(r'prefix = """(.*?)"""', SRC, re.S).group(1).replace("{{", "{").replace("}}", "}")
PURL = os.environ.get("PARSER_URL", "http://127.0.0.1:8105/v1"); PMODEL = os.environ.get("PARSER_MODEL", "judge")

def parse(text):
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

def official_aggregate(query_data_list, plans):
    """Port of official eval.py eval_score() for an arbitrary subset (same logic, same order)."""
    hardC = {l: {d: [] for d in [3, 5, 7]} for l in ['easy', 'medium', 'hard']}
    commC = {l: {d: [] for d in [3, 5, 7]} for l in ['easy', 'medium', 'hard']}
    delivery_cnt = 0; store = []
    for qd, plan in zip(query_data_list, plans):
        qd = dict(qd)
        if type(qd['local_constraint']) == str: qd['local_constraint'] = eval(qd['local_constraint'])
        if plan:
            delivery_cnt += 1; cs = commonsense_eval(qd, plan)
        else: cs = None
        hd = hard_eval(qd, plan) if cs and cs['is_not_absent'][0] and cs['is_valid_information_in_sandbox'][0] else None
        store.append({'commonsense_constraint': cs, 'hard_constraint': hd})
        commC[qd['level']][qd['days']].append(cs); hardC[qd['level']][qd['days']].append(hd)
    def statistics(st):
        res = {l: {d: {} for d in st[l]} for l in st}
        for l, ds in st.items():
            for d, dl in ds.items():
                for dct in dl:
                    if dct:
                        for k, v in dct.items():
                            res[l][d].setdefault(k, {"true": 0, "false": 0})
                            res[l][d][k]["true"] += v.count(True); res[l][d][k]["false"] += v.count(False)
        return res
    constraint_record = {k: {d: {'house rule': 0, 'cuisine': 0, 'room type': 0, 'transportation': 0} for d in [3, 5, 7]} for k in ['medium', 'hard']}
    cmap = {'house rule': 'valid_room_rule', 'cuisine': 'valid_cuisine', 'room type': 'valid_room_type', 'transportation': 'valid_transportation'}
    mcr = {k: {d: {'valid_room_rule': 0, 'valid_cuisine': 0, 'valid_room_type': 0, 'valid_transportation': 0} for d in [3, 5, 7]} for k in ['medium', 'hard']}
    count_record = {k: {d: 0 for d in [3, 5, 7]} for k in ['easy', 'medium', 'hard']}
    for u in query_data_list:
        lc = eval(u['local_constraint']) if type(u['local_constraint']) == str else u['local_constraint']
        count_record[u['level']][u['days']] += 1
        for key in constraint_record['medium'][3]:
            if lc[key] != None:
                constraint_record[u['level']][u['days']][key] += 1; mcr[u['level']][u['days']][cmap[key]] += 1
    csp, hsp = statistics(commC), statistics(hardC)
    dis = {"commonsense": {"pass": 0, "total": 0}, "hard": {"pass": 0, "total": 0}}
    kd = {'commonsense': ['is_valid_information_in_current_city', 'is_valid_information_in_sandbox', 'is_reasonable_visiting_city', 'is_valid_restaurants', 'is_valid_transportation', 'is_valid_attractions', 'is_valid_accommodation', 'is_not_absent'],
          'hard': ['valid_cost', 'valid_room_rule', 'valid_cuisine', 'valid_room_type', 'valid_transportation']}
    for c in ['commonsense', 'hard']:
        st = csp if c == 'commonsense' else hsp
        for key in st:
            for key2 in st[key]:
                for key3 in kd[c]:
                    if key3 in st[key][key2]:
                        dis[c]['pass'] += st[key][key2][key3]['true']
                        if c == 'hard':
                            if key == 'hard' and key3 in ['valid_room_rule', 'valid_cuisine', 'valid_room_type', 'valid_transportation']:
                                dis[c]['total'] += mcr[key][key2][key3]
                            elif key == 'medium' and key3 in ['valid_room_rule', 'valid_cuisine', 'valid_room_type']:
                                dis[c]['total'] += mcr[key][key2][key3]
                            elif key3 in ['valid_cost', 'valid_visitng_city_number', 'valid_days']:
                                dis[c]['total'] += count_record[key][key2]
                        else:
                            dis[c]['total'] += count_record[key][key2]
    # official micro denominators are the fixed per-split constants (= 8*N commonsense; applicable-hard count); computed here:
    N = len(query_data_list)
    hard_total = sum(count_record[l][d] for l in count_record for d in count_record[l]) + \
        sum(mcr['hard'][d][k] for d in [3, 5, 7] for k in mcr['hard'][d]) + \
        sum(mcr['medium'][d][k] for d in [3, 5, 7] for k in ['valid_room_rule', 'valid_cuisine', 'valid_room_type'])
    fa = fc = fh = 0; per = []
    for idx in range(N):
        s = store[idx]; c_ok = h_ok = None
        if s['commonsense_constraint']:
            c_ok = True; h_ok = True
            for it in s['commonsense_constraint']:
                if s['commonsense_constraint'][it][0] is not None and not s['commonsense_constraint'][it][0]: c_ok = False; break
            if s['hard_constraint'] is None:
                per.append({"delivered": True, "cs_pass": c_ok, "hard_pass": None, "final": False, "store": s}); continue
            for it in s['hard_constraint']:
                if s['hard_constraint'][it][0] is not None and s['hard_constraint'][it][0] == False: h_ok = False; break
            fc += c_ok; fh += h_ok; fa += (c_ok and h_ok)
        per.append({"delivered": bool(s['commonsense_constraint']), "cs_pass": c_ok, "hard_pass": h_ok, "final": bool(c_ok and h_ok), "store": s})
    res = {"N": N, "Delivery Rate": delivery_cnt / N,
           "Commonsense Constraint Micro Pass Rate": dis['commonsense']['pass'] / (8 * N),
           "Commonsense Constraint Macro Pass Rate": fc / N,
           "Hard Constraint Micro Pass Rate": dis['hard']['pass'] / hard_total,
           "Hard Constraint Macro Pass Rate": fh / N, "Final Pass Rate": fa / N,
           "_denoms": {"commonsense_micro": 8 * N, "hard_micro": hard_total, "counted_hard_total_official_loop": dis['hard']['total']}}
    return res, per

if __name__ == "__main__":
    if sys.argv[1:] == ["gold"]:   # positive control: annotated gold plans, no parser
        qs = list(FULL); plans = [eval(q["annotated_plan"])[1] for q in qs]
        res, _ = official_aggregate(qs, plans); print("gold45", json.dumps(res))
    else:
        print(__doc__)
