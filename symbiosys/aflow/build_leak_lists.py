#!/usr/bin/env python3
"""Offline-item entity lists for the Stage I leakage gate (leak_gate.py). Run in the TravelPlanner venv (pandas) for tp.
Writes $SYMBIOSYS_LEAK_DIR (default $WORK/leak_lists)/<DS>.json = {"entities": {string: placeholder}, "regex": {}}. These lists contain
strings from the offline items, so they are built locally and not distributed.
  tp:   for the offline (train) items: org/dest and every city/state in the queries and reference plans, flight numbers,
        restaurant/attraction/accommodation names in the reference plans, and the sandbox DB names (restaurants, attractions,
        accommodations) of every offline city (names >= 8 chars containing a space). Placeholder per kind.
  foqa: gold answer strings (leaves of the answer, >= 4 chars, not pure numbers < 5 chars) and the titles of the necessary
        evidence pages.
  bcp:  gold answers (>= 4 chars; single words only if they contain a digit) + titles of gold/evidence documents.
  hotpotqa: gold answers (multi-word, or numbers >= 5 chars) + supporting-fact titles (multi-word).
  humaneval_pro: function names of the problems (raw + new, >= 6 chars) + hidden-solution/test literals.
  bcb:  hidden-solution/test literals + fitted attributes (every entry point is task_func).
usage: build_leak_lists.py <tp|foqa|bcp|hotpotqa|humaneval_pro|bcb>"""
import os as _os
ROOT = _os.environ.get("SYMBIOSYS_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
WORK = _os.environ.get("SYMBIOSYS_WORK", _os.path.join(ROOT, "work"))
import json, os, sys, re
OUT_DIR = os.environ.get("SYMBIOSYS_LEAK_DIR", f"{WORK}/leak_lists"); os.makedirs(OUT_DIR, exist_ok=True)
OFF = f"{ROOT}/bench/splits/offline"
b = sys.argv[1]
ent = {}
def add(s, ph):
    s = str(s or "").strip()
    if len(s) >= 3 and s not in ("-", "None"): ent.setdefault(s, ph)
def hidden_code_entities(prompt, code):
    """hidden-solution / hidden-test knowledge of an offline item: string literals (4..60 chars) and
    sklearn-style fitted attributes (name_) that occur in its canonical solution or test code but NOT in its own prompt."""
    lits = {m.group(2) for m in re.finditer(r"([\'\"])([^\'\"\n]{4,60})\1", code)}
    attrs = set(re.findall(r"\.(\w+_)\b", code))
    GENERIC = {"utf-8", "utf8", "ascii", "latin-1", "UTF-8", "None", "True", "False"}
    def specific(x):
        return x.strip() and not re.fullmatch(r"[A-Za-z]+", x) and x not in GENERIC
    return {x for x in lits | attrs if specific(x) and x not in prompt}
if b == "tp":
    import pandas as pd
    D = json.load(open(f"{WORK}/upstream/MASFly/dataset/travelplanner/train/travelplanner_train_dataset.json"))
    DB = f"{WORK}/upstream/TravelPlanner/database"
    cs = [l.split("\t") for l in open(f"{DB}/background/citySet_with_states.txt").read().strip().split("\n")]
    state_of = {c: s for c, s in cs}; states = {s for _, s in cs}
    cities = set()
    for i in [int(x[1:]) for x in open(f"{OFF}/tp.txt").read().split()]:
        q = D[i]; cities |= {q["org"], q["dest"]}
        for s in states:
            if re.search(r"\b" + re.escape(s) + r"\b", q["query"]): add(s, "<State>")
        for d in eval(q["annotated_plan"])[1]:
            cc = str(d.get("current_city", ""))
            for c in re.split(r"from | to ", cc):
                c = c.strip().strip(",")
                if c in state_of: cities.add(c)
            t = str(d.get("transportation", ""))
            for f in re.findall(r"F\d{7}", t): add(f, "<FlightNumber>")
            for k, ph in (("breakfast", "<Restaurant>"), ("lunch", "<Restaurant>"), ("dinner", "<Restaurant>"),
                          ("accommodation", "<Accommodation>"), ("attraction", "<Attraction>")):
                for part in str(d.get(k, "-")).split(";"):
                    part = part.strip().rstrip(".")
                    if part and part != "-": add(part.rsplit(",", 1)[0].strip(), ph)
    for c in cities: add(c, "<City>"); add(state_of.get(c), "<State>")
    for f, col, ccol, ph in (("restaurants/clean_restaurant_2022.csv", "Name", "City", "<Restaurant>"),
                             ("attractions/attractions.csv", "Name", "City", "<Attraction>"),
                             ("accommodations/clean_accommodations_2022.csv", "NAME", "city", "<Accommodation>")):
        df = pd.read_csv(f"{DB}/{f}")
        for n in df[df[ccol].isin(cities)][col].dropna().astype(str):
            n = n.strip()
            if len(n) >= 8 and " " in n: add(n, ph)
    out = {"dataset": "NBTravelPlanner", "n": len(ent), "regex": {}, "entities": ent}
elif b == "foqa":
    DEV = {q["id"]: q for q in json.load(open(f"{WORK}/data/fanoutqa/fanout-final-dev.json"))}
    def leaves(a):
        if isinstance(a, dict): return [x for k, v in a.items() for x in [k] + leaves(v)]
        if isinstance(a, list): return [x for v in a for x in leaves(v)]
        return [a]
    GEO = {"United States", "United Kingdom", "Soviet Union", "New Zealand", "South Africa", "South Korea", "North Korea", "Saudi Arabia",
           "United Arab Emirates", "European Union", "Czech Republic", "Hong Kong", "New York", "Sri Lanka", "Costa Rica", "Puerto Rico",
           "New Jersey", "New Mexico", "North Carolina", "South Carolina", "North Dakota", "South Dakota", "West Virginia", "Rhode Island",
           "New Hampshire", "Great Britain", "Northern Ireland", "Latin America", "North America", "South America", "Middle East"}
    def specific(s):
        if s in GEO: return False
        if " " not in s:
            t = s.replace(",", "")
            return bool(re.fullmatch(r"\d+\.\d+", t)) or (t.isdigit() and len(t) >= 5)
        return True
    for qid in open(f"{OFF}/foqa.txt").read().split():
        q = DEV[qid]
        for a in leaves(q["answer"]):
            s = str(a).strip()
            if isinstance(a, bool) or len(s) < 4 or not specific(s): continue
            add(s, "<Answer>")
        for e in q.get("necessary_evidence", []):
            if specific(e["title"]): add(e["title"], "<Entity>")
    out = {"dataset": "NBFanOutQA", "n": len(ent), "regex": {}, "entities": ent}
if b == "bcp":
    for l in open(f"{WORK}/upstream/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl"):
        d = json.loads(l)
        if str(d["query_id"]) not in set(open(f"{OFF}/bcp.txt").read().split()): continue
        a = str(d["answer"]).strip()
        if len(a) >= 4 and (" " in a or re.search(r"\d", a)): add(a, "<Answer>")
        for key in ("gold_docs", "evidence_docs"):
            docs = d.get(key) or []
            if isinstance(docs, str):
                import ast; docs = ast.literal_eval(docs)
            for doc in docs:
                m = re.search(r"title: (.+)", doc.get("text", ""))
                if m:
                    t = m.group(1).split(" - ")[0].strip()
                    if " " in t and len(t) >= 8: add(t, "<Entity>")
    out = {"dataset": "NBBCP", "n": len(ent), "regex": {}, "entities": ent}
if b == "hotpotqa":
    for l in open(f"{WORK}/data/hotpotqa/hotpotqa_train_offline.jsonl"):
        d = json.loads(l)
        if d["_id"] not in set(open(f"{OFF}/hotpotqa.txt").read().split()): continue
        a = str(d["answer"]).strip()
        if len(a) >= 4 and (" " in a or (a.replace(",", "").isdigit() and len(a) >= 5)): add(a, "<Answer>")
        for t, _ in d.get("supporting_facts", []):
            if " " in t and len(t) >= 8: add(t, "<Entity>")
    out = {"dataset": "T0HotpotQA", "n": len(ent), "regex": {}, "entities": ent}
if b == "humaneval_pro":
    items = {int(x["id"]): x for x in json.load(open(f"{ROOT}/bench/codepro/data/humaneval_pro.json"))}
    for i in open(f"{OFF}/humaneval_pro.txt").read().split():
        x = items[int(i)]
        for fn in re.findall(r"^\s*def\s+(\w+)\s*\(", x["raw_problem"] + "\n" + x["new_problem"], re.M):
            if len(fn) >= 6: add(fn, "<Function>")
        for y in hidden_code_entities(x["raw_problem"] + x["new_problem"], x["raw_solution"] + "\n" + x["new_solution"] + "\n" + x["test_code"]): add(y, "<HiddenLiteral>")
    out = {"dataset": "T0HEPro", "n": len(ent), "regex": {}, "entities": ent}
if b == "bcb":
    sys.path.insert(0, f"{ROOT}/bench/bcb")
    from eval_case import get_item
    for i in open(f"{OFF}/bcb.txt").read().split():
        it = get_item(i)
        for x in hidden_code_entities(it["instruct_prompt"], it["canonical_solution"] + "\n" + it["test"]): add(x, "<HiddenLiteral>")
    out = {"dataset": "T0BCB", "n": len(ent), "regex": {}, "entities": ent}
DS = out["dataset"]
json.dump(out, open(f"{OUT_DIR}/{DS}.json", "w"), indent=0, ensure_ascii=False)
print(DS, out["n"], "entities ->", f"{OUT_DIR}/{DS}.json")
