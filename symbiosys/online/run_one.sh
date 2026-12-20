#!/bin/bash
# Deployed SymbioSys: run one task with the online composer (symbiosys/online/compose.py).
# Learned experience: experience/<app>/stage1.json (workflow template + principles) and experience/stage2/
# (Stage II state, guide, capability table, idle references). The composer reads the live serving state from the
# gateway /status endpoint and places each step on a model pool.
# usage: run_one.sh <app> <task_id> <out_json>
#   SYMBIOSYS_MODE=policy (default) | off  (off = same serving path with the composer disabled: all steps on L)
ROOT="${SYMBIOSYS_ROOT:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)}"; WORK="${SYMBIOSYS_WORK:-$ROOT/work}"
export SYMBIOSYS_ROOT="$ROOT" SYMBIOSYS_WORK="$WORK"
export PAR_FANOUT=${PAR_FANOUT:-composer} SYMBIOSYS_PER_STEP_TIERS=1 THINK_BUDGET=0 SYMBIOSYS_S2_CF=0 SYMBIOSYS_S2_CF_REPEAT=0
[ -z "${RT_INNER:-}" ] && exec ${PYTHON:-python3} "$ROOT/harness/common/rt_run.py" aflow "$(readlink -f "$0")" "$@"
source "$ROOT/symbiosys/scenario.sh"
EXP="${SYMBIOSYS_EXPERIENCE:-$ROOT/experience}"; D="$(cd "$(dirname "$0")" && pwd)"
OUT="$(realpath -m "$3")"; mkdir -p "$(dirname "$OUT")"
fail() { echo "{\"bench\": \"$1\", \"case_id\": \"$2\", \"status\": \"$3\", \"answer_text\": \"\", \"calls\": [], \"n_llm_calls\": 0, \"meta\": {\"system\": \"symbiosys\"}}" > "$OUT"; exit 3; }
export SYMBIOSYS_STATE="${SYMBIOSYS_STATE:-$EXP/$1/stage1.json}"
[ -f "$SYMBIOSYS_STATE" ] || fail "$1" "$2" "error:stage1_state_missing_$1"
case "${SYMBIOSYS_MODE:-policy}" in
  policy) ;;
  off) export SYMBIOSYS_S2_POLICY=off ;;
  *) fail "$1" "$2" "error:unknown_mode_${SYMBIOSYS_MODE}" ;;
esac
export SYMBIOSYS_SYSTEM_LABEL="symbiosys_${SYMBIOSYS_MODE:-policy}"
export SYMBIOSYS_S2_OWN_CALLS="${SYMBIOSYS_S2_OWN_CALLS:-$WORK/logs/symbiosys/own_calls.jsonl}"
export SYMBIOSYS_S2_CAPABILITY="${SYMBIOSYS_S2_CAPABILITY:-$EXP/stage2/capability_table.json}"
export SYMBIOSYS_S2_IDLE_REFS="${SYMBIOSYS_S2_IDLE_REFS:-$EXP/stage2/idle_refs.json}"
export SYMBIOSYS_COMPOSER_CAP="${SYMBIOSYS_COMPOSER_CAP:-2048}"
export SYMBIOSYS_GUIDE="${SYMBIOSYS_GUIDE:-$EXP/stage2/guide.md}" SYMBIOSYS_TABLE_K="${SYMBIOSYS_TABLE_K:-3}"
if [ "${SYMBIOSYS_S2_POLICY:-on}" != "off" ]; then
  export SYMBIOSYS_S2_STATE="${SYMBIOSYS_S2_STATE:-$EXP/stage2/stage2_state.json}"
  [ -f "$SYMBIOSYS_S2_STATE" ] || fail "$1" "$2" "error:stage2_state_missing"
fi
mkdir -p "$(dirname "$SYMBIOSYS_S2_OWN_CALLS")"
exec "${AFLOW_PYTHON:-$WORK/venvs/aflow/bin/python}" "$D/compose.py" "$1" "$2" "$OUT" > "${OUT%.json}.log" 2>&1
