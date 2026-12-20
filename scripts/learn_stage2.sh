#!/bin/bash
# Offline Stage II learning (serving scenarios: capability knowledge + guidelines) over all six applications.
# Rounds alternate background-load scenarios held by serving/load/bg_ctl.sh (elastic replicas asleep); the examiner
# (teacher) edits the Stage II state. Needs the serving stack, the Stage I states in experience/<app>/stage1.json and the
# teacher proxy. Outputs: $SYMBIOSYS_WORK/runs/stage2/.
# usage: scripts/learn_stage2.sh [learn|dry] [--dry-run]      (dry = no model calls, canned decisions; CPU only)
source "$(dirname "$0")/_common.sh" "$@"
case "${1:-}" in -h|--help) sed -n '2,6p' "$0"; exit 0 ;; esac
MODE="${1:-learn}"; [ "$MODE" = "--dry-run" ] && MODE=learn
[ "$MODE" = dry ] || { need_aflow; need_teacher; }
export SYMBIOSYS_S2_M_CONC="${SYMBIOSYS_S2_M_CONC:-64}"
run "${PYTHON:-python3}" "$ROOT/symbiosys/stage2/learn.py" "$MODE"
