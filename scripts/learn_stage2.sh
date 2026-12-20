#!/bin/bash
# Offline Stage II learning (serving scenarios: capability knowledge + guidelines) over all six applications.
# Rounds alternate background-load scenarios held by serving/load/bg_ctl.sh (elastic replicas asleep); each scenario's
# all-L baseline is measured first; the examiner (teacher) edits the Stage II state. Needs the serving stack, the Stage I
# states in experience/<app>/stage1.json, the idle tier A/B tables of scripts/measure_stage1.sh (an application without one
# falls back to the shipped experience/<app>/tier_ab.md) and the teacher proxy. Afterwards builds the capability table.
# Outputs: $SYMBIOSYS_WORK/runs/stage2/ (frozen state: $SYMBIOSYS_WORK/runs/frozen/s2_state.json), capability_table.json.
# usage: scripts/learn_stage2.sh [learn|dry] [--dry-run]      (dry = no model calls, canned decisions; CPU only)
source "$(dirname "$0")/_common.sh" "$@"
case "${1:-}" in -h|--help) sed -n '2,8p' "$0"; exit 0 ;; esac
MODE="${1:-learn}"; [ "$MODE" = "--dry-run" ] && MODE=learn
[ "$MODE" = dry ] || { need_aflow; need_teacher; }
export SYMBIOSYS_S2_M_CONC="${SYMBIOSYS_S2_M_CONC:-64}"
export SYMBIOSYS_TIER_AB_DIR="${SYMBIOSYS_TIER_AB_DIR:-$WORK/runs/stage1_tier_ab}"
# idle per-token references of the pools: the paper's calibration unless recalibrated on this stack
# (SYMBIOSYS_S2_IDLE_REFS=$WORK/idle_refs.json python3 symbiosys/stage2/serving_state.py calib-idle)
export SYMBIOSYS_S2_IDLE_REFS="${SYMBIOSYS_S2_IDLE_REFS:-$([ -f "$WORK/idle_refs.json" ] && echo "$WORK/idle_refs.json" || echo "$ROOT/experience/stage2/idle_refs.json")}"
for a in bcp tp bcb foqa hotpotqa humaneval_pro; do
  [ -f "$SYMBIOSYS_TIER_AB_DIR/$a/tier_ab.md" ] && echo "tier A/B $a: measured ($SYMBIOSYS_TIER_AB_DIR/$a)" || echo "tier A/B $a: shipped (experience/$a/tier_ab.md)"
done
run "${PYTHON:-python3}" "$ROOT/symbiosys/stage2/learn.py" "$MODE"
[ "$MODE" = learn ] && run "${PYTHON:-python3}" "$ROOT/symbiosys/stage2/build_capability_table.py" "${SYMBIOSYS_S2_RUNS:-$WORK/runs/stage2}" "$SYMBIOSYS_TIER_AB_DIR" "$WORK/runs/stage2/capability_table.json"
exit 0
