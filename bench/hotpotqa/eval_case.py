#!/usr/bin/env python3
"""Shared per-case evaluator for HotpotQA in AFlow's official setting (FoundationAgents/AFlow @3f45721,
benchmarks/hotpotqa.py HotpotQABenchmark.normalize_answer / calculate_score, copied verbatim below).
score = AFlow token-F1(normalize(prediction), normalize(gold)) on the WHOLE answer text (official metric).
em    = normalize(prediction) == normalize(gold) (same normalize_answer; HotpotQA-official EM definition).
pass  = em (for convenience; the official AFlow number is the mean of score/F1).
Only adaptations: text up to the last '</think>' is dropped; one leading "Answer:"/"Final answer:" label is dropped.
Data: bench/hotpotqa/data/{hotpotqa_validate,hotpotqa_test,hotpotqa_train_offline}.jsonl (created by bench/hotpotqa/prepare.sh).
CLI:    python3 eval_case.py <item_id> <answer_text_file|->     (item ids: HotpotQA _id, or v<idx>/t<idx>)
Import: from eval_case import eval_case; eval_case(item_id, text)"""
import json, os, sys
HERE = os.environ.get("HOTPOTQA_DIR", os.path.dirname(os.path.abspath(__file__)))
DATA = {"v": os.path.join(HERE, "data", "hotpotqa_validate.jsonl"), "t": os.path.join(HERE, "data", "hotpotqa_test.jsonl"),
        "o": os.path.join(HERE, "data", "hotpotqa_train_offline.jsonl")}  # o = the 20 offline-learning items (official HotpotQA TRAIN split)
_C = {}; _IDX = {}
UNSCORABLE = {"5a8b3d795542997f31a41cc1", "5ae4988655429970de88d9c1"}  # test t284 gold "!!!", t381 "The The": normalize to empty -> F1 always 0; excluded from eval pool

def rows(split):
    if split not in _C:
        _C[split] = [json.loads(l) for l in open(DATA[split])]
        for i, r in enumerate(_C[split]): r["_id"] = str(r["_id"]); _IDX[r["_id"]] = (split, i)
    return _C[split]

def get_item(item_id):
    s = str(item_id).strip()
    rows("v"); rows("t")
    if os.path.exists(DATA["o"]): rows("o")
    if s in _IDX: sp, i = _IDX[s]; return rows(sp)[i]
    if s[:1] in "vto" and s[1:].isdigit(): return rows(s[0])[int(s[1:])]
    raise KeyError(item_id)

# AFlow benchmarks/hotpotqa.py HotpotQABenchmark.normalize_answer / calculate_score, copied VERBATIM (stdlib only)
# so the evaluator imports cleanly from any venv/python version (importing AFlow's module pulls pandas/numpy).
import re, string
from collections import Counter
class _AFlowHotpotQAScorer:
    def normalize_answer(self, s: str) -> str:
        def remove_articles(text):
            return re.sub(r"\b(a|an|the)\b", " ", text)
        def white_space_fix(text):
            return " ".join(text.split())
        def remove_punc(text):
            exclude = set(string.punctuation)
            return "".join(ch for ch in text if ch not in exclude)
        def lower(text):
            return text.lower()
        return white_space_fix(remove_articles(remove_punc(lower(s))))
    def calculate_score(self, ground_truth: str, prediction: str):
        prediction_tokens = self.normalize_answer(prediction).split()
        ground_truth_tokens = self.normalize_answer(ground_truth).split()
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0, prediction
        precision = 1.0 * num_same / len(prediction_tokens)
        recall = 1.0 * num_same / len(ground_truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        return f1, prediction

def _bench():
    return _AFlowHotpotQAScorer()

_ANS_LABEL = re.compile(r"^\s*(?:\*\*)?(?:final\s+)?answer\s*(?:\*\*)?\s*[:\uff1a]\s*(?:\*\*)?", re.I)
def strip_reasoning(t):
    t = t or ""
    t = t.rsplit("</think>", 1)[1] if "</think>" in t else t
    # answer extraction (not metric): drop ONE leading "Answer:" / "Final answer:" label,
    # identically for every run.
    return _ANS_LABEL.sub("", t, count=1)

_B = None
def eval_case(*args):
    global _B
    if len(args) == 3: args = args[1:]
    item_id, text = args
    it = get_item(item_id)
    if _B is None: _B = _bench()
    pred = strip_reasoning(text if isinstance(text, str) else "")
    f1, _ = _B.calculate_score(it["answer"], pred)
    em = _B.normalize_answer(pred) == _B.normalize_answer(it["answer"])
    return {"pass": bool(em), "score": float(f1), "unscorable_gold": it["_id"] in UNSCORABLE,
            "detail": {"bench": "hotpotqa", "item_id": it["_id"], "f1": float(f1), "em": bool(em), "gold": it["answer"],
                       "type": it.get("type"), "level": it.get("level")}}

if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3: a = a[1:]
    if len(a) != 2: print(__doc__); sys.exit(2)
    txt = sys.stdin.read() if a[1] == "-" else open(a[1], encoding="utf-8", errors="replace").read()
    print(json.dumps(eval_case(a[0], txt)))
