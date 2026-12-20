#!/bin/bash
# Idle per-step tier A/B measurement of the Stage I states (the input Stage II reads; symbiosys/stage1/measure.py).
# For each application: r0 = the state with every step on L, then the same flow with one step at a time moved to S and
# to M (plus the application's compensated-form cells), 20 offline items each, template defaults, idle stack.
# Needs the serving stack (scripts/serve.sh start) and bench/<app>/prepare.sh; no teacher calls. State: experience/<app>/stage1.json
# (or SYMBIOSYS_START_STATE). Output: $SYMBIOSYS_WORK/runs/stage1_tier_ab/<app>/tier_ab.{json,md}, read by learn_stage2.sh.
# usage: scripts/measure_stage1.sh <bcp|hotpotqa|foqa|humaneval_pro|bcb|tp|all> [--dry-run]
#   all = r0 of every application first (the predicted-JCT pricing uses all six), then the cells.
source "$(dirname "$0")/_common.sh" "$@"
case "${1:-}" in -h|--help|"") sed -n '2,8p' "$0"; exit 0 ;; esac
APPS="$1"; [ "$APPS" = all ] && APPS="bcp tp bcb foqa hotpotqa humaneval_pro"
for a in $APPS; do case "$a" in bcp|hotpotqa|foqa|humaneval_pro|bcb|tp) ;; *) echo "unknown app $a"; exit 2 ;; esac; done
need_aflow
export THINK_BUDGET=0 SYMBIOSYS_CONC="${SYMBIOSYS_CONC:-6}"
for a in $APPS; do run "${PYTHON:-python3}" "$ROOT/symbiosys/stage1/measure.py" "$a" r0; done
for a in $APPS; do run "${PYTHON:-python3}" "$ROOT/symbiosys/stage1/measure.py" "$a" cells; done
echo "tables: ${SYMBIOSYS_TIER_AB_DIR:-$WORK/runs/stage1_tier_ab}/<app>/tier_ab.md"
