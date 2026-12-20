#!/usr/bin/env python3
"""Official task text for HotpotQA as AFlow gives it to models (benchmarks/hotpotqa.py evaluate_problem:57-60):
paragraphs = [item[1] for item in context if list]; context_str = "\\n".join(" ".join(p) for p in paragraphs);
inputs = f"Context: {context_str}\\n\\nQuestion: {question}\\n\\nAnswer:". Round_1 IO: Custom(input, instruction="")
-> TextFormatter (unchanged) -> one user message, no system message. (Distractor setting: 10 paragraphs, titles dropped.)
Usage: python3 get_task.py <item_id>"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_case import get_item

def get_task(*args):
    it = get_item(args[-1])
    paragraphs = [item[1] for item in it["context"] if isinstance(item[1], list)]
    context_str = "\n".join(" ".join(paragraph) for paragraph in paragraphs)
    inputs = f"Context: {context_str}\n\nQuestion: {it['question']}\n\nAnswer:"
    return {"bench": "hotpotqa", "item_id": it["_id"], "question": it["question"], "context_str": context_str,
            "instruction": "", "user": inputs, "messages": [{"role": "user", "content": inputs}],
            "type": it.get("type"), "level": it.get("level"),
            "answer_format": "official metric = token F1 of the WHOLE answer text vs gold (short answers score higher)",
            "note": "AFlow round_1 IO: no system message, empty instruction"}

if __name__ == "__main__":
    print(json.dumps(get_task(sys.argv[-1]), indent=1))
