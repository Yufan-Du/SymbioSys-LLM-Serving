#!/bin/bash
# Online serving run of SymbioSys at one load level: replay an id-only arrival file (requests at their arrival times)
# against symbiosys/online/run_one.sh on the idle serving stack, then score it. Uses the deployed experience in
# experience/ (or SYMBIOSYS_STATE / SYMBIOSYS_S2_STATE / SYMBIOSYS_GUIDE). Needs the serving stack (scripts/serve.sh start).
# usage: scripts/run_online.sh <light|medium|heavy|arrivals.json> [--app <bcp|hotpotqa|foqa|humaneval_pro|bcb|tp>] [--run-id ID] [--dry-run]
#   --app keeps only that application's arrivals (same arrival times). Output: $SYMBIOSYS_WORK/runs/<run-id>/ (_score.txt).
source "$(dirname "$0")/_common.sh" "$@"
case "${1:-}" in -h|--help|"") sed -n '2,6p' "$0"; exit 0 ;; esac
LEVEL="$1"; shift; APP=""; RID=""
while [ $# -gt 0 ]; do case "$1" in
  --app) APP="$2"; shift 2 ;; --run-id) RID="$2"; shift 2 ;; --dry-run) shift ;; *) echo "unknown argument $1"; exit 2 ;; esac; done
case "$LEVEL" in light) ARR=$ROOT/harness/arrivals/arrivals_light_300.json ;; medium) ARR=$ROOT/harness/arrivals/arrivals_medium_600.json ;;
  heavy) ARR=$ROOT/harness/arrivals/arrivals_heavy_900.json ;; *) ARR="$LEVEL" ;; esac
[ -f "$ARR" ] || { echo "no arrival file $ARR"; exit 2; }
TAG=$(basename "${ARR%.json}"); TAG=${TAG#arrivals_}
if [ -n "$APP" ]; then
  case "$APP" in bcp|hotpotqa|foqa|humaneval_pro|bcb|tp) ;; *) echo "unknown app $APP"; exit 2 ;; esac
  SUB="$WORK/arrivals/${TAG}_$APP.json"; mkdir -p "$WORK/arrivals"
  run "${PYTHON:-python3}" - "$ARR" "$APP" "$SUB" <<'PY'
import json, hashlib, sys
src, app, out = sys.argv[1:]
A = json.load(open(src)); arr = [a for a in A["arrivals"] if a["bench"] == app]
A.update(arrivals=arr, n_total=len(arr), per_bench={app: len(arr)}, benches=1, filtered_from=A["sha1"],
         sha1=hashlib.sha1(json.dumps(arr, sort_keys=True).encode()).hexdigest())
json.dump(A, open(out, "w"), indent=1); print(f"{len(arr)} arrivals of {app} -> {out}")
PY
  ARR="$SUB"; TAG="${TAG}_$APP"
fi
need_aflow
run bash "$ROOT/harness/run_experiment.sh" "$ARR" "${RID:-symbiosys_${TAG}_$(date -u +%Y%m%dT%H%M%SZ)}"
