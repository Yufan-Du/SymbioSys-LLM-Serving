#!/bin/bash
# BigCodeBench-Instruct (full, v0.1.4, 1140 tasks). Data: Hugging Face dataset bigcode/bigcodebench (v0.1.4 parquet).
# Official harness: https://github.com/bigcode-project/bigcodebench @09dd993 (sanitize, calibrated stub, untrusted_check), executed
#   inside the official evaluation image bigcodebench/bigcodebench-evaluate (bench/bcb/eval_case.py; BCBH_MODE=docker by default).
# Licence: BigCodeBench dataset and harness are Apache-2.0. Nothing is re-hosted here.
source "$(dirname "$0")/../common.sh"; need "$PYTHON" git docker
D="$DATA/bigcodebench"; mkdir -p "$D"
hf_get bigcode/bigcodebench "data/v0.1.4-00000-of-00001.parquet" "$D/bcb_v0.1.4.parquet" || log "if the parquet name differs, list the dataset files of bigcode/bigcodebench (v0.1.4) and adjust"
if [ ! -s "$D/bcb.jsonl" ]; then
  "$PYTHON" - "$D" <<'PY'
import sys, json
import pandas as pd
D = sys.argv[1]
df = pd.read_parquet(f"{D}/bcb_v0.1.4.parquet")
with open(f"{D}/bcb.jsonl", "w") as f:
    for r in json.loads(df.to_json(orient="records")): f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("tasks", len(df), "expected 1140")
PY
fi
clone_at https://github.com/bigcode-project/bigcodebench.git 09dd993 "$D/official"
docker image inspect bigcodebench/bigcodebench-evaluate:latest >/dev/null 2>&1 || docker pull bigcodebench/bigcodebench-evaluate:latest
link_data bcb "$D/bcb.jsonl" bcb.jsonl; ln -sfn "$D/official" "$BENCH_DIR/bcb/official"
verify bcb
