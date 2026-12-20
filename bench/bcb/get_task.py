#!/usr/bin/env python3
"""BigCodeBench (full) Instruct task text exactly as the official harness sends it to OpenAI-compatible chat models
(provider/openai.py -> utility.make_raw_chat_prompt(tokenizer=None), split="instruct"):
  user = f"{instruction_prefix}\\n{instruct_prompt.strip()}\\n"
  instruction_prefix = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
  (the response_prefix/prefill is not sent when tokenizer=None). One user message, no system message.
Official sampling defaults: greedy temperature 0 (generate.py), top_p 0.95 (openai_request.py); max_new_tokens 1280 default
(we use the shared reasoning budget instead). Usage: python3 get_task.py <task_id|number>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_case import get_item
INSTRUCTION_PREFIX = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
def get_task(*args):
    it = get_item(args[-1]); user = f"{INSTRUCTION_PREFIX}\n{it['instruct_prompt'].strip()}\n"
    return {"bench": "bcb", "item_id": it["task_id"], "split": "instruct", "instruction": INSTRUCTION_PREFIX, "user": user,
            "messages": [{"role": "user", "content": user}], "entry_point": it["entry_point"], "libs": it["libs"],
            "temperature": 0, "top_p": 0.95}
if __name__ == "__main__": print(json.dumps(get_task(sys.argv[-1]), indent=1))
