#!/bin/bash
# Offline Stage I learning for one application (workflow template + task-conditioned principles), as in the paper:
# 20 rounds of teacher-guided tree search on the 20 offline items, then freeze3 (top-3 versions run twice more, best
# three-run mean) and publish. Needs bench/<app>/prepare.sh done, the serving stack (scripts/serve.sh start) and
# ANTHROPIC_API_KEY (or `ant auth login`) for the teacher proxy, which is started if not running. Installs the AFlow
# runtime (symbiosys/aflow/setup.sh) and builds the app's leak list if missing. experience/ is not touched.
# usage: scripts/learn_stage1.sh <bcp|hotpotqa|foqa|humaneval_pro|bcb|tp> [--dry-run]
source "$(dirname "$0")/_common.sh" "$@"
case "${1:-}" in -h|--help|"") sed -n '2,7p' "$0"; exit 0 ;; esac
APP="$1"; S1="$ROOT/symbiosys/stage1"
case "$APP" in bcp|hotpotqa|foqa|humaneval_pro|bcb|tp) ;; *) echo "unknown app $APP"; exit 2 ;; esac
need_aflow
declare -A DS=([tp]=NBTravelPlanner [foqa]=NBFanOutQA [bcp]=NBBCP [hotpotqa]=T0HotpotQA [humaneval_pro]=T0HEPro [bcb]=T0BCB)
LPY="${PYTHON:-python3}"; [ "$APP" = tp ] && LPY="$WORK/venvs/travelplanner/bin/python"   # tp lists need pandas
[ -f "${SYMBIOSYS_LEAK_DIR:-$WORK/leak_lists}/${DS[$APP]}.json" ] || run "$LPY" "$ROOT/symbiosys/aflow/build_leak_lists.py" "$APP"
need_teacher
export THINK_BUDGET=0
for cmd in learn freeze3 publish; do run "${PYTHON:-python3}" "$S1/learn.py" "$APP" "$cmd"; done
echo "frozen state: ${SYMBIOSYS_FROZEN_DIR:-$WORK/stage1_frozen}/$APP/state.json  (copy to experience/$APP/stage1.json to deploy)"
