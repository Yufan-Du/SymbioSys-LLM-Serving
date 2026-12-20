#!/bin/bash
# TravelPlanner (https://github.com/OSU-NLP-Group/TravelPlanner @e52c87f), with the dataset copies shipped by MASFly
# (https://github.com/LARS-research/MASFly @16b7b60, dataset/travelplanner/{train,validation}; same content as HF osunlp/TravelPlanner).
# Ids: evaluation = validation index 0-179 (bench/splits/eval/tp.txt); offline learning = 't<i>' = train index (bench/splits/offline/tp.txt).
# Scoring (bench/tp/evaluate.py, bench/tp/tp_score_server.py): plan text -> JSON by one shared parser LLM for every system (Qwen3-32B
#   "judge", thinking off, temperature 0, official postprocess/parsing.py prompt), then the official commonsense/hard constraint checkers
#   and a line-for-line port of the official eval_score aggregation. Tool server for workflow systems: bench/tp/tp_tools_server.py (8096).
# Licence: TravelPlanner code is MIT; dataset per the upstream terms; MASFly per its LICENSE. Nothing is re-hosted here.
source "$(dirname "$0")/../common.sh"; need "$PYTHON" git
UP="$WORK/upstream"; D="$DATA/travelplanner"; mkdir -p "$UP" "$D/train" "$D/validation"
clone_at https://github.com/OSU-NLP-Group/TravelPlanner.git e52c87f4ac348a3410c46dc3553c519db5ec5e23 "$UP/TravelPlanner"
clone_at https://github.com/LARS-research/MASFly 16b7b60919cef823c2abfcc2579a9f9037ba3821 "$UP/MASFly"
for s in train validation; do
  src="$UP/MASFly/dataset/travelplanner/$s/travelplanner_${s}_dataset.json"
  if [ -s "$src" ]; then cp -n "$src" "$D/$s/"; else log "MASFly copy of $s missing; export HF osunlp/TravelPlanner split $s as a JSON list to $D/$s/travelplanner_${s}_dataset.json"; fi
done
if [ ! -d "$UP/TravelPlanner/database/flights" ]; then
  cat <<MSG
NEXT (manual): download the TravelPlanner database (see the upstream README) to $UP/TravelPlanner/database/
(subdirs accommodations attractions background flights googleDistanceMatrix restaurants), create the venv
$WORK/venvs/travelplanner from the upstream requirements.txt, and link the database into the MASFly tree:
  ln -sfn $UP/TravelPlanner/database $UP/MASFly/dataset/travelplanner/database
MSG
fi
verify tp
