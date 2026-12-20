#!/usr/bin/env python3
"""Official task text, exactly as eval/run_api.py sends it to API models.
   utils.py map_{humaneval,mbpp}_pro_problem (identical for both) + prompt_template.PROMPT_WRAPPER_API
   (template has no {response} slot, so response_prefix is NOT sent) + run_api.make_request system msg, T=0.2.
Usage: python get_task.py <humaneval_pro|mbpp_pro> <item_id>
"""
import json, sys
from eval_case import get_item, norm_bench, _key

SYSTEM = ("You are an exceptionally intelligent coding assistant that consistently delivers accurate and "
          "reliable responses to user instructions.")
PROMPT_WRAPPER_API = """
@@ Instruction
{instruction}
@@ Response
"""


def get_task(bench, item_id):
    bench = norm_bench(bench)
    p = get_item(bench, item_id)
    prompt1 = p["raw_problem"].strip()
    prompt2 = p["new_problem"].strip()
    instruction = f"""Write a solution of python file to the following problems, the solution of the second problem requires single or multiple calls to the first solution.
```python
{prompt1}
{prompt2}
```"""
    if bench == "bigcodebench_lite_pro":  # utils.py map_bigcodebench_lite_pro_problem: extra blank line before ```
        instruction = instruction[:-3] + "\n```"
    user = PROMPT_WRAPPER_API.format(instruction=instruction)
    return {"bench": bench, "item_id": _key(bench, item_id), "instruction": instruction, "system": SYSTEM,
            "user": user, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "temperature": 0.2,
            "problem_headers": [prompt1, prompt2],
            "note": "official run_api.py direct prompting; answer must contain BOTH functions in a ```python block"}


if __name__ == "__main__":
    print(json.dumps(get_task(sys.argv[1], sys.argv[2]), indent=1))
