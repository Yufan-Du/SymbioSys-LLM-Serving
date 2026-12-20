"""FanOutQA official rule-based accuracy (fanoutqa.eval.string.answer_in_text): score = loose, pass = strict."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from foqa_common import score
def eval_case(*args):
    qid, text = args[-2], args[-1]
    s = score(str(qid), text or "")
    return {"pass": s["strict"], "score": s["loose"], "detail": s}
