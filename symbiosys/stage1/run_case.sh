#!/bin/bash
# Run one task with a Stage I workflow state (symbiosys/stage1/executor.py) through the uniform harness
# (harness/common/rt_run.py: uniform LLM client, 32768-token output cap, scenario sentence).
# usage: run_case.sh <app> <task_id> <out_json>    env: SYMBIOSYS_STATE=<path to a Stage I state.json>
ROOT="${SYMBIOSYS_ROOT:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)}"; WORK="${SYMBIOSYS_WORK:-$ROOT/work}"
export SYMBIOSYS_ROOT="$ROOT" SYMBIOSYS_WORK="$WORK"
[ -z "${RT_INNER:-}" ] && exec ${PYTHON:-python3} "$ROOT/harness/common/rt_run.py" aflow "$(readlink -f "$0")" "$@"
source "$ROOT/symbiosys/scenario.sh"
D="$(cd "$(dirname "$0")" && pwd)"
OUT="$(realpath -m "$3")"; mkdir -p "$(dirname "$OUT")"
exec "${AFLOW_PYTHON:-$WORK/venvs/aflow/bin/python}" "$D/executor.py" "$1" "$2" "$OUT" > "${OUT%.json}.log" 2>&1
