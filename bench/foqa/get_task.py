"""FanOutQA task loader (bench name 'foqa'); every system receives the same task text (foqa_common.task_text)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from foqa_common import task_text, DEV, ANSWER_RULE
def get_task(*args):
    qid = str(args[-1])
    return {"bench": "foqa", "item_id": qid, "question": DEV[qid]["question"], "user": task_text(qid), "instruction": ANSWER_RULE}
