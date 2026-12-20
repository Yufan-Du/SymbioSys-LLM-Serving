#!/bin/bash
# HotpotQA (distractor setting) in AFlow's framing (10 paragraphs, titles dropped; see bench/hotpotqa/get_task.py).
# Source: the AFlow data archive (https://github.com/FoundationAgents/AFlow @3f45721, data/download_data.py, "datasets" entry)
#   -> hotpotqa_validate.jsonl (200) and hotpotqa_test.jsonl (800). Evaluation ids (bench/splits/eval/hotpotqa.txt) are test _ids.
#   Offline-learning ids (bench/splits/offline/hotpotqa.txt) are "hard" questions of the official HotpotQA TRAIN split
#   (http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json); this script extracts them into hotpotqa_train_offline.jsonl.
# Licence: HotpotQA is CC BY-SA 4.0; AFlow is MIT. Nothing is re-hosted here.
source "$(dirname "$0")/../common.sh"; need curl "$PYTHON" tar
D="$DATA/hotpotqa"; mkdir -p "$D"
TAR="$D/aflow_data.tar.gz"
if [ ! -s "$D/hotpotqa_test.jsonl" ]; then
  "$PYTHON" -c "import gdown" 2>/dev/null || "$PYTHON" -m pip install -q gdown
  [ -s "$TAR" ] || "$PYTHON" -m gdown "https://drive.google.com/uc?export=download&id=1DNoegtZiUhWtvkd2xoIuElmIi4ah7k8e" -O "$TAR"
  tar -xzf "$TAR" -C "$D" --wildcards '*hotpotqa_validate.jsonl' '*hotpotqa_test.jsonl'
  find "$D" -mindepth 2 -name 'hotpotqa_*.jsonl' -exec mv -n {} "$D/" \;
fi
sha "$D/hotpotqa_validate.jsonl" "$D/hotpotqa_test.jsonl"
if [ ! -s "$D/hotpotqa_train_offline.jsonl" ]; then
  fetch http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json "$D/hotpot_train_v1.1.json"
  "$PYTHON" - "$D" "$ROOT/bench/splits/offline/hotpotqa.txt" <<'PY'
import json, sys
D, ids = sys.argv[1], open(sys.argv[2]).read().split()
rows = {r["_id"]: r for r in json.load(open(f"{D}/hotpot_train_v1.1.json"))}
with open(f"{D}/hotpotqa_train_offline.jsonl", "w") as f:
    for i in ids: f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
print("offline items", len(ids))
PY
fi
for n in hotpotqa_validate.jsonl hotpotqa_test.jsonl hotpotqa_train_offline.jsonl; do link_data hotpotqa "$D/$n" "$n"; done
verify hotpotqa
