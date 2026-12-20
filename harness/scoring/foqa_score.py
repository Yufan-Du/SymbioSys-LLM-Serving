"""FanOutQA scoring for score_run.py, run with the FanOutQA venv ($SYMBIOSYS_WORK/venvs/fanoutqa): official rule-based
fanoutqa.eval.string.answer_in_text via bench/foqa/foqa_common.score -> loose (main metric) and strict.
usage: <foqa venv python> foqa_score.py <in.json: [{key, case, text}]> <out.json>"""
import json, os, sys
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "bench", "foqa"))
from foqa_common import score
X = json.load(open(sys.argv[1])); out = []
for x in X:
    s = score(str(x["case"]), x["text"] or "")
    out.append({"key": x["key"], "case": x["case"], "loose": float(s["loose"]), "strict": bool(s["strict"])})
json.dump({"per_item": out}, open(sys.argv[2], "w"), indent=1)
