"""Leakage gate for the Stage I learner: if a proposed template or principle contains an entity string of an offline item
($SYMBIOSYS_LEAK_DIR/<DS>.json, built locally by build_leak_lists.py: cities, flight numbers and venue names for
TravelPlanner; gold answers and evidence titles for the QA applications; hidden literals for the code applications), the
learner rejects or sanitises it (find / sanitize). Without a list for the dataset the gate is a no-op."""
import os as _os
ROOT = _os.environ.get("SYMBIOSYS_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
WORK = _os.environ.get("SYMBIOSYS_WORK", _os.path.join(ROOT, "work"))
import json, os, re
LEAK_DIR = os.environ.get("SYMBIOSYS_LEAK_DIR", f"{WORK}/leak_lists")
BENCH = {"NBTravelPlanner": "tp", "NBFanOutQA": "foqa", "NBBCP": "bcp", "T0HotpotQA": "hotpotqa", "T0HEPro": "humaneval_pro", "T0BCB": "bcb"}
_CACHE = {}


def _load(ds):
    if ds not in _CACHE:
        p = f"{LEAK_DIR}/{ds}.json"
        if not os.path.exists(p):
            _CACHE[ds] = None
        else:
            d = json.load(open(p)); ents = sorted(d["entities"], key=len, reverse=True)
            rx = re.compile(r"(?<![\w])(" + "|".join(re.escape(e) for e in ents) + r")(?![\w])") if ents else None
            _CACHE[ds] = (rx, d["entities"], [(re.compile(k), v) for k, v in d.get("regex", {}).items()])
    return _CACHE[ds]


def find(ds, text):
    L = _load(ds)
    if not L: return []
    rx, ents, extra = L
    hits = sorted(set(rx.findall(text))) if rx else []
    for r, ph in extra: hits += sorted(set(r.findall(text)))
    return sorted(set(hits))


def sanitize(ds, text):
    L = _load(ds)
    if not L: return text
    rx, ents, extra = L
    if rx: text = rx.sub(lambda m: ents.get(m.group(1), "<Entity>"), text)
    for r, ph in extra: text = r.sub(ph, text)
    return text
