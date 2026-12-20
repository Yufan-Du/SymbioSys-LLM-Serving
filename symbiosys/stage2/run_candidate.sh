#!/bin/bash
# Run one task with a Stage II candidate (symbiosys/stage2/candidate_runner.py): Stage I workflow + candidate serving
# experience, per-step pools through the thinking-disabled shims. Same harness chain as symbiosys/stage1/run_case.sh.
# usage: run_candidate.sh <app> <task_id> <out_json>
#   env: SYMBIOSYS_STATE (Stage I state.json), SYMBIOSYS_S2_STATE (Stage II state), SYMBIOSYS_S2_POLICY on|off
ROOT="${SYMBIOSYS_ROOT:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)}"; WORK="${SYMBIOSYS_WORK:-$ROOT/work}"
export SYMBIOSYS_ROOT="$ROOT" SYMBIOSYS_WORK="$WORK"
[ -z "${RT_INNER:-}" ] && exec ${PYTHON:-python3} "$ROOT/harness/common/rt_run.py" aflow "$(readlink -f "$0")" "$@"
source "$ROOT/symbiosys/scenario.sh"
export SYMBIOSYS_PER_STEP_TIERS=1 THINK_BUDGET=0
D="$(cd "$(dirname "$0")" && pwd)"
OUT="$(realpath -m "$3")"; mkdir -p "$(dirname "$OUT")"
exec "${AFLOW_PYTHON:-$WORK/venvs/aflow/bin/python}" "$D/candidate_runner.py" "$1" "$2" "$OUT" > "${OUT%.json}.log" 2>&1
