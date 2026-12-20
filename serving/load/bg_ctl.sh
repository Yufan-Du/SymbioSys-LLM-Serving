#!/bin/bash
# Background-load controller for the Stage II learning rounds (symbiosys/stage2/learn.py calls it) and for manual experiments.
#   bg_ctl.sh start <S|M|L> <conc> [tag]  start background_loadgen.py hold (synthetic ~600-word prompts, max_tokens 1024, ignore_eos) with
#                                         <conc> requests in flight on the pool's gateway; pin the elastic replicas asleep (gateway
#                                         POST /admin/autoscaler?on=0; an already-awake elastic replica is drained and put to sleep first);
#                                         write $BG_DIR/<ts>_<pool><conc>/bg_spec.json and $BG_DIR/ACTIVE; print BG_SPEC=<path>
#   bg_ctl.sh stop                        stop file; wait for the generator to exit (TERM after 100 s); unpin once the loaded pool's
#                                         latency window has decayed; add per-pool lat_ratio statistics over [start+30 s, stop], elastic
#                                         events and a busy verdict to bg_spec.json; remove ACTIVE
#   bg_ctl.sh status | unpin (emergency autoscaler?on=1) | selftest (S 4 for 40 s on an idle stack)
# Paper concurrencies (calibrated per serving stack with calibrate_background.sh; see serving/configs/calibration_example.json):
#   L 32 = L-medium, L 64 = L-heavy, S 48 = S-busy, M 64 = M-busy.
# A watchdog unpins and writes <dir>/ENDED_EARLY if the generator dies without the stop file (the caller must still call stop).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../configs/env.sh"
BGD=${BG_DIR:-$WORK/background}; ACTIVE=$BGD/ACTIVE; GW=http://127.0.0.1:$PORT_GW_CONTROL; LOG=$BGD/bg_ctl.log
LG=$HERE/background_loadgen.py; EVF=$LOGS/gateway/events.jsonl
mkdir -p "$BGD"; say(){ echo "$(date -u +%FT%TZ) [$1] ${*:2}" | tee -a "$LOG"; }
gw_autoscaler(){ curl -s -m 5 $GW/status | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin).get("autoscaler"))' 2>/dev/null; }
pin(){ curl -s -m 5 -X POST "$GW/admin/autoscaler?on=0"; }; unpin(){ curl -s -m 5 -X POST "$GW/admin/autoscaler?on=1"; }
el_states(){ curl -s -m 5 $GW/status | "$PYTHON" -c "import json,sys; d=json.load(sys.stdin); print(' '.join(r['name']+'='+r['state'] for p in d['pools'].values() for r in p['replicas'] if r.get('elastic')))" 2>/dev/null; }
el_awake(){ el_states | tr ' ' '\n' | grep -vE '=ASLEEP$' | cut -d= -f1 | tr '\n' ' '; }
pool_ratio(){ curl -s -m 5 $GW/status | "$PYTHON" -c "import json,sys; d=json.load(sys.stdin); p=d['pools']['$1']; print(p['signals'].get('lat_ratio') or 0, sum((r.get('gw_inflight') or 0) for r in p['replicas']))" 2>/dev/null; }
# unpin only once the gateway's latency window has decayed (loaded pool lat_ratio < 2.0, or no in-flight for 60 s; max 120 s):
# an immediate unpin after a hold would wake the elastic replica on the stale window
safe_unpin(){ local pool=$1 w=0 r i t_idle=""; while [ $w -lt 120 ]; do set -- $(pool_ratio $pool); r=${1:-0}; i=${2:-0}
    if awk -v r="$r" 'BEGIN{exit !(r+0 < 2.0)}'; then break; fi
    if [ "$i" = 0 ]; then [ -n "$t_idle" ] || t_idle=$w; [ $((w - t_idle)) -ge 60 ] && break; else t_idle=""; fi
    sleep 5; w=$((w+5)); done
  echo "$(date -u +%FT%TZ) unpin after ${w}s decay wait (pool $pool lat_ratio=${r:-?} inflight=${i:-?})" >> ${2:-/dev/null}; unpin; }
case "${1:-}" in
start)
  POOL=${2:-}; CONC=${3:-}; TAG=${4:-manual}
  case "$POOL" in S|M|L) ;; *) say start "REFUSED: pool '$POOL' not in S|M|L"; exit 2 ;; esac
  case "$CONC" in ''|*[!0-9]*) say start "REFUSED: conc '$CONC' not an integer"; exit 2 ;; esac; [ "$CONC" -ge 1 ] && [ "$CONC" -le 256 ] || { say start "REFUSED: conc $CONC outside 1..256"; exit 2; }
  [ -f "$ACTIVE" ] && { say start "REFUSED: a background is ACTIVE ($(cat "$ACTIVE")) -> bg_ctl.sh stop first"; exit 3; }
  if pgrep -f "background_load[g]en.py hold" > /dev/null; then say start "REFUSED: a background generator is already alive"; exit 3; fi
  TS=$(date -u +%Y%m%dT%H%M%SZ); D=$BGD/${TS}_${POOL}${CONC}; mkdir -p "$D"
  BEFORE=$(gw_autoscaler); PRE_EL=$(el_states); R=$(pin); sleep 1; A=$(gw_autoscaler)
  [ "$A" = False ] || { say start "pin FAILED: autoscaler=$A after admin/autoscaler?on=0 (resp ${R:0:80})"; unpin > /dev/null; rmdir "$D" 2>/dev/null; exit 4; }
  SLEPT=""; AW=$(el_awake)
  if [ -n "$AW" ]; then say start "elastic replica(s) AWAKE before the hold: $AW -> /admin/sleep (drain) and wait"
    for rn in $AW; do RS=$(curl -s -m 30 -X POST "$GW/admin/sleep?replica=$rn"); echo "$(date -u +%FT%TZ) admin/sleep $rn -> ${RS:0:120}" >> "$D/events.log"; SLEPT="$SLEPT $rn"; done
    w=0; while [ -n "$(el_awake)" ] && [ $w -lt 120 ]; do sleep 5; w=$((w+5)); done
    if [ -n "$(el_awake)" ]; then say start "REFUSED: elastic still awake after ${w}s ($(el_states))"; [ "$BEFORE" = True ] && unpin > /dev/null; mv "$D" "$D.refused_awake"; exit 5; fi
    say start "elastic now all ASLEEP after ${w}s"; fi
  setsid nohup "$PYTHON" "$LG" hold --pool $POOL --conc $CONC --log "$D/bg.jsonl" --stop-file "$D/stop" ${BG_LOADGEN_ARGS:-} > "$D/loadgen.out" 2>&1 < /dev/null &
  PID=$!; T0=$(date +%s)
  setsid nohup bash -c "while kill -0 $PID 2>/dev/null; do sleep 10; done; if [ ! -f '$D/stop' ]; then date +%s > '$D/ENDED_EARLY'; echo \"\$(date -u +%FT%TZ) generator pid $PID ended without stop; unpin in 75 s\" >> '$D/events.log'; sleep 75; curl -s -m 5 -X POST '$GW/admin/autoscaler?on=1' > /dev/null; fi" > /dev/null 2>&1 < /dev/null &
  WPID=$!
  "$PYTHON" - "$D" "$POOL" "$CONC" "$TAG" "$T0" "$PID" "$WPID" "$BEFORE" "$R" "$PRE_EL" "$SLEPT" "$(el_states)" "$LG" "${BG_LOADGEN_ARGS:-}" <<'PY'
import hashlib, json, sys
D, pool, conc, tag, t0, pid, wpid, before, resp, pre_el, slept, at_start, lg, lgargs = sys.argv[1:15]
spec = {"pool": pool, "conc": int(conc), "tag": tag, "bg_start": int(t0), "bg_stop": None, "pid": int(pid), "watchdog_pid": int(wpid),
        "loadgen_md5": hashlib.md5(open(lg, "rb").read()).hexdigest()[:8], "autoscaler_before": before, "pinned": True, "pin_resp": resp[:120],
        "elastic_before_hold": pre_el, "elastic_slept_before_hold": slept.split(), "elastic_at_hold_start": at_start,
        "prompt_source": "synthetic pseudo-word filler (background_loadgen.py hold), ignore_eos", "loadgen_args": lgargs}
json.dump(spec, open(f"{D}/bg_spec.json", "w"), indent=1)
PY
  echo "$D" > "$ACTIVE.tmp" && mv "$ACTIVE.tmp" "$ACTIVE"
  say start "pool=$POOL conc=$CONC tag=$TAG pid=$PID watchdog=$WPID pinned (autoscaler $BEFORE -> False) -> $D"
  echo "BG_SPEC=$D/bg_spec.json" ;;
stop)
  [ -f "$ACTIVE" ] || { say stop "nothing ACTIVE (autoscaler=$(gw_autoscaler))"; exit 1; }
  D=$(cat "$ACTIVE"); PID=$("$PYTHON" -c "import json; print(json.load(open('$D/bg_spec.json'))['pid'])" 2>/dev/null)
  touch "$D/stop"; w=0; while [ -n "$PID" ] && kill -0 $PID 2>/dev/null && [ $w -lt 100 ]; do sleep 5; w=$((w+5)); done
  if [ -n "$PID" ] && kill -0 $PID 2>/dev/null; then
    if tr '\0' ' ' < /proc/$PID/cmdline 2>/dev/null | grep -q "background_loadgen.py hold .*$D/bg.jsonl"; then kill -TERM $PID; say stop "generator pid $PID still alive after ${w}s -> TERM"; fi
  fi
  T1=$(date +%s); POOL0=$("$PYTHON" -c "import json; print(json.load(open('$D/bg_spec.json'))['pool'])" 2>/dev/null || echo L)
  R=$(safe_unpin $POOL0 "$D/events.log"); sleep 1; A=$(gw_autoscaler)
  "$PYTHON" - "$D" "$T1" "$R" "$A" "$EVF" <<'PY'
import json, os, statistics, sys
D, t1, resp, auto, evf = sys.argv[1:6]; t1 = int(t1); sp = json.load(open(f"{D}/bg_spec.json")); pool = sp["pool"]; t0 = sp["bg_start"]
own = []
if os.path.isfile(f"{D}/bg.jsonl"):
    for l in open(f"{D}/bg.jsonl"):
        try: d = json.loads(l)
        except Exception: continue
        if isinstance(d.get("gw"), dict) and "_err" not in d["gw"] and isinstance(d.get("t"), (int, float)): own.append(d)
win = [d for d in own if t0 + 30 <= d["t"] <= t1]
def stats(m):
    v = [d["gw"][m]["lat_ratio"] for d in win if d["gw"].get(m) and d["gw"][m].get("lat_ratio") is not None]
    i = [d["gw"][m]["gw_inflight"] for d in win if d["gw"].get(m) and d["gw"][m].get("gw_inflight") is not None]
    return {"lat_ratio_mean": round(statistics.mean(v), 3) if v else None, "lat_ratio_median": round(statistics.median(v), 3) if v else None,
            "lat_ratio_max": round(max(v), 3) if v else None, "n": len(v), "gw_inflight_mean": round(statistics.mean(i), 2) if i else None}
evs = []
if os.path.isfile(evf):
    for l in open(evf):
        try: e = json.loads(l)
        except Exception: continue
        if e.get("event") in ("wake_start", "wake_done", "sleep_done", "drain_start") and t0 - 5 <= e.get("ts", 0) <= t1 + 5:
            evs.append({"ts": e["ts"], "iso": e.get("iso"), "event": e["event"], "model": e.get("model"), "replica": e.get("replica"), "reason": e.get("reason")})
el = f"{pool}_el"; awake = [d for d in win if ((d["gw"].get(pool) or {}).get("states") or {}).get(el) == "AWAKE"]
st = {m: stats(m) for m in ("S", "M", "L")}; lr = st[pool]["lat_ratio_mean"]; minr = 3.0 if (pool == "L" and sp["conc"] >= 64) else 2.0
wakes = [e for e in evs if e["event"] == "wake_done" and e.get("model") == pool]
if lr is None: verdict = "undetermined (no samples in the window)"
elif wakes: verdict = f"relieved: elastic {wakes[0]['replica']} woke while pinned ({wakes[0].get('reason')})"
elif awake: verdict = f"relieved: elastic {el} was AWAKE during the hold ({len(awake)}/{len(win)} samples)"
elif lr < minr: verdict = f"not busy (lat_ratio mean {lr} < {minr})"
else: verdict = f"busy (lat_ratio mean {lr} >= {minr}, elastic asleep)"
sp.update({"bg_stop": t1, "window_s": max(0, t1 - t0 - 30), "samples_window": st, "elastic_events": evs, "loaded_pool_elastic_awake_samples": f"{len(awake)}/{len(win)}",
           "busy_verdict": verdict, "unpin_resp": resp[:120], "autoscaler_after": auto, "ended_early": os.path.isfile(f"{D}/ENDED_EARLY"), "pinned": False})
json.dump(sp, open(f"{D}/bg_spec.json", "w"), indent=1)
print(f"pool={pool} conc={sp['conc']} window={sp['window_s']}s loaded_pool_lat_ratio_mean={lr} verdict='{verdict}' ended_early={sp['ended_early']} autoscaler_after={auto}")
PY
  rm -f "$ACTIVE"; say stop "$D stopped; unpinned after decay wait (autoscaler now $A; elastics $(el_states))"
  [ "$A" = True ] || { say stop "WARNING: autoscaler still $A after unpin -> retry"; unpin > /dev/null; } ;;
status)
  if [ -f "$ACTIVE" ]; then D=$(cat "$ACTIVE"); echo "ACTIVE $D"; "$PYTHON" -c "import json; d=json.load(open('$D/bg_spec.json')); print({k: d[k] for k in ('pool','conc','tag','bg_start','pid','pinned')})"; tail -1 "$D/bg.jsonl" 2>/dev/null | cut -c1-300; [ -f "$D/ENDED_EARLY" ] && echo "ENDED_EARLY $(cat "$D/ENDED_EARLY")"; else echo "no ACTIVE background"; fi
  echo "autoscaler=$(gw_autoscaler) generators=$(pgrep -f 'background_load[g]en.py' | wc -l) elastics: $(el_states)" ;;
unpin) R=$(unpin); say unpin "emergency unpin resp ${R:0:80}; autoscaler now $(gw_autoscaler)" ;;
selftest)
  say selftest "start S 4 for 40 s"; out=$(bash "$0" start S 4 selftest) || { say selftest "FAIL: start refused: $out"; exit 1; }
  D=$(cat "$ACTIVE"); [ "$(gw_autoscaler)" = False ] || { say selftest "FAIL: autoscaler not False after start"; bash "$0" stop; exit 1; }
  sleep 40; bash "$0" stop
  ok=1; [ -f "$ACTIVE" ] && ok=0; [ "$(gw_autoscaler)" = True ] || ok=0; pgrep -f "background_load[g]en.py" > /dev/null && ok=0
  say selftest "$([ $ok = 1 ] && echo PASS || echo FAIL) spec=$D/bg_spec.json"; [ $ok = 1 ] ;;
*) echo "usage: bg_ctl.sh start <S|M|L> <conc> [tag] | stop | status | unpin | selftest"; exit 2 ;;
esac
