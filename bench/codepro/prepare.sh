#!/bin/bash
# HumanEval-Pro (CodeEval-Pro). Data: Hugging Face dataset CodeEval-Pro/humaneval-pro (split "train", 164 items, ids 0-163).
# Official harness: https://github.com/CodeEval-Pro/CodeEval-Pro @36f292e (eval/run_api.py prompt and extraction, eval/santize.py,
#   HF evaluate code_eval execution; bench/codepro/codeeval_execute.py is the Apache-2.0 execute.py of HF evaluate, unmodified).
# Upstream defects 20 and 21 are never used. Licence: see the upstream repository; HumanEval is MIT. Nothing is re-hosted here.
source "$(dirname "$0")/../common.sh"; need "$PYTHON" git
D="$DATA/codeeval_pro"; mkdir -p "$D"
hf_get CodeEval-Pro/humaneval-pro data/train-00000-of-00001.parquet "$D/humaneval-pro.parquet"
if [ ! -s "$D/humaneval_pro.json" ]; then
  "$PYTHON" - "$D" <<'PY'
import sys, json
import pandas as pd   # pip install pandas pyarrow
D = sys.argv[1]
rows = json.loads(pd.read_parquet(f"{D}/humaneval-pro.parquet").to_json(orient="records"))
json.dump(rows, open(f"{D}/humaneval_pro.json", "w"), ensure_ascii=False)
print("items", len(rows), "expected 164")
PY
fi
clone_at https://github.com/CodeEval-Pro/CodeEval-Pro.git 36f292e "$D/official"
link_data codepro "$D/humaneval_pro.json" humaneval_pro.json
verify humaneval_pro
