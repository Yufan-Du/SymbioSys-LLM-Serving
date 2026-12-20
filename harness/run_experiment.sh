#!/bin/bash
# One online serving run of SymbioSys: replay an arrival file against symbiosys/online/run_one.sh on an idle serving stack, then score it.
#   1. refuse unless the stack is idle (replay/idlecheck.py: no replay / per-case / background-load process, elastic replicas asleep,
#      no requests in flight); record gateway /status and md5s of gateway.py, gateway.json, chat_shim.py;
#   2. 120 s idle (no background load);
#   3. replay/replay.py with PER_REQ_CUTOFF_S=900 (per request, from its own arrival), GLOBAL_CUTOFF_S=1200 backstop, RUN_DEADLINE_S=1800,
#      THINK_BUDGET=0, PAR_FANOUT=1, SYS_BACKEND=fixed;
#   4. stamp think_budget into every output and _replay.json; record gateway /status after;
#   5. scoring/score_run.py -> <outdir>/_score.txt and _scored.json (skip with SCORE=0).
# usage: run_experiment.sh <light|medium|heavy|path/to/arrivals.json> [run_id]
#   e.g. run_experiment.sh medium symbiosys_medium_run1     -> $SYMBIOSYS_WORK/runs/symbiosys_medium_run1/
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../serving/configs/env.sh"
SYSN=symbiosys; LEVEL=${1:?light|medium|heavy|arrivals.json}; RID=${2:-${SYSN}_$(basename "${LEVEL%.json}")_run1}
case "$LEVEL" in light) ARR=$HERE/arrivals/arrivals_light_300.json ;; medium) ARR=$HERE/arrivals/arrivals_medium_600.json ;;
  heavy) ARR=$HERE/arrivals/arrivals_heavy_900.json ;; *) ARR=$(realpath "$LEVEL") ;; esac
[ -f "$ARR" ] || { echo "no arrival file $ARR"; exit 2; }
BACKEND=fixed; export SYSTEM_RUNNER="${SYSTEM_RUNNER:-$ROOT/symbiosys/online/run_one.sh}"
O=$RUNS/$RID; [ -e "$O/_replay.json" ] && { echo "$O already holds a run; use a new run id"; exit 2; }
mkdir -p "$O"; L=$O/run_log.txt
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$L"; }
export PER_REQ_CUTOFF_S=${PER_REQ_CUTOFF_S:-900} GLOBAL_CUTOFF_S=${GLOBAL_CUTOFF_S:-1200} RUN_DEADLINE_S=${RUN_DEADLINE_S:-1800}
export THINK_BUDGET=0 SYS_BACKEND=$BACKEND PAR_FANOUT=${PAR_FANOUT:-1}
log "system $SYSN backend $BACKEND arrivals $(basename "$ARR") content sha1 $("$PYTHON" -c "import json;print(json.load(open('$ARR'))['sha1'])") outdir $O"
if ! "$PYTHON" "$HERE/replay/idlecheck.py" >> "$L" 2>&1; then log "REFUSED: serving stack not idle (see $L)"; exit 3; fi
curl -s "http://127.0.0.1:$PORT_GW_CONTROL/status" > "$O/gw_status_before.json"
md5sum "$ROOT/serving/gateway/gateway.py" "${GATEWAY_CONFIG:-$ROOT/serving/configs/gateway.json}" "$ROOT/serving/shims/chat_shim.py" >> "$L"
GWL=$LOGS/gateway; log "gateway log lines before: events $(wc -l < "$GWL/events.jsonl" 2>/dev/null || echo 0) requests $(wc -l < "$GWL/requests.jsonl" 2>/dev/null || echo 0)"
log "idle 120 s (no background load)"; sleep "${IDLE_BEFORE_S:-120}"
log "replay start PER_REQ_CUTOFF_S=$PER_REQ_CUTOFF_S GLOBAL_CUTOFF_S=$GLOBAL_CUTOFF_S RUN_DEADLINE_S=$RUN_DEADLINE_S THINK_BUDGET=$THINK_BUDGET PAR_FANOUT=$PAR_FANOUT"
"$PYTHON" "$HERE/replay/replay.py" "$SYSN" "$ARR" "$O" $((RUN_DEADLINE_S + 60)) >> "$L" 2>&1
log "replay end"
"$PYTHON" - "$O" "$THINK_BUDGET" <<'PY' >> "$L" 2>&1
import json, glob, sys, os
O, tb = sys.argv[1], sys.argv[2]; n = 0
for f in glob.glob(f"{O}/[0-9][0-9][0-9]_*.json"):
    try: d = json.load(open(f))
    except Exception: continue
    if isinstance(d, dict):
        d.setdefault("meta", {})["think_budget"] = tb; json.dump(d, open(f + ".tbtmp", "w"), indent=2, ensure_ascii=False); os.replace(f + ".tbtmp", f); n += 1
R = json.load(open(f"{O}/_replay.json")); R["think_budget"] = tb; json.dump(R, open(f"{O}/_replay.json", "w"), indent=1)
print("think_budget stamped on", n, "outputs")
PY
curl -s "http://127.0.0.1:$PORT_GW_CONTROL/status" > "$O/gw_status_after.json"
log "gateway log lines after: events $(wc -l < "$GWL/events.jsonl" 2>/dev/null || echo 0) requests $(wc -l < "$GWL/requests.jsonl" 2>/dev/null || echo 0)"
if [ "${SCORE:-1}" = 1 ]; then
  "$PYTHON" "$HERE/scoring/score_run.py" "$O" > "$O/_score.txt" 2>&1 && log "scored -> $O/_score.txt" || log "scoring failed, see $O/_score.txt"
fi
log DONE
