#!/bin/bash
# Elastic replica pool + gateway control. Processes are stopped by PID / process group / docker name only.
#   ./elastic.sh start_pool    start L_el (docker, GPUs 6-7) -> prepay the first sleep (sleep, wake, sleep) -> asleep;
#                              then S_el (GPU6) and M_el (GPU7) in parallel, each prepaid and left asleep
#   ./elastic.sh start_gw      start the gateway (per-model ports + control port, configs/gateway.json)
#   ./elastic.sh start         start_pool + start_gw   (requires GPUs 6-7 to be free)
#   ./elastic.sh restart_el S|M  restart one elastic S/M replica and leave it asleep
#   ./elastic.sh stop_gw       stop the gateway (pool keeps its state)
#   ./elastic.sh stop          stop_gw + stop S_el/M_el + remove the L_el container
#   ./elastic.sh status        ports, elastic states (is_sleeping), GPU 6-7 memory, host RAM
# Env: GW_ARGS (extra gateway args, e.g. "--no-autoscaler"); S_UTIL/M_UTIL (0.90), L_UTIL (0.80).
set -u
. "$(dirname "$0")/../configs/env.sh"
E="$ROOT/serving/gateway"; CFG="${GATEWAY_CONFIG:-$ROOT/serving/configs/gateway.json}"; P=$WORK/pids; L=$LOGS/gateway; mkdir -p $P $L
PY=$SERVE_VENV/bin/python
S_UTIL=${S_UTIL:-0.90}; M_UTIL=${M_UTIL:-0.90}; L_UTIL=${L_UTIL:-0.80}   # 0.80 for L_el (0.85 ran out of memory next to a woken S_el/M_el)
ts() { date -u +%FT%TZ; }
log() { echo "$(ts) $*" | tee -a $L/elastic_sh.log; }
up() { curl -s -m 5 -o /dev/null -w "%{http_code}" http://127.0.0.1:$1/v1/models 2>/dev/null | grep -q 200; }
sleeping() { curl -s -m 10 http://127.0.0.1:$1/is_sleeping; }
wait_up() { local port=$1 lim=$2 t0=$(date +%s); while ! up $port; do
  [ $(( $(date +%s) - t0 )) -gt $lim ] && { log "TIMEOUT waiting for :$port"; return 1; }; sleep 5; done
  log ":$port up after $(( $(date +%s) - t0 )) s"; }
prepay_and_sleep() {  # first /sleep after cold start allocates pinned host buffers (23-31 s); pay it now, end asleep
  local port=$1; local a b c
  a=$(curl -s -m 600 -o /dev/null -w "%{time_total}" -X POST "http://127.0.0.1:$port/sleep?level=1")
  b=$(curl -s -m 600 -o /dev/null -w "%{time_total}" -X POST "http://127.0.0.1:$port/wake_up")
  c=$(curl -s -m 600 -o /dev/null -w "%{time_total}" -X POST "http://127.0.0.1:$port/sleep?level=1")
  log ":$port prepay sleep1=${a}s wake=${b}s sleep2=${c}s is_sleeping=$(sleeping $port)"; }
gpu67() { nvidia-smi -i 6,7 --query-gpu=index,memory.used,memory.total --format=csv,noheader | tr '\n' ' '; }
kill_pg() {  # kill process group whose leader pid is in $1 (TERM, then KILL after 20 s)
  local f=$1; [ -f $f ] || return 0; local pid=$(cat $f)
  if kill -0 $pid 2>/dev/null; then kill -TERM -- -$pid 2>/dev/null || kill -TERM $pid
    for i in $(seq 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
    kill -0 $pid 2>/dev/null && kill -KILL -- -$pid 2>/dev/null; fi
  rm -f $f; }

# elastic S/M launch (M = Qwen3.8-27B-FP8 + MTP3, identical to the base M; override with M_MODEL/M_SPEC)
M_MODEL=${M_MODEL:-Qwen3.8-27B-FP8}; M_SPEC=${M_SPEC-'{"method":"mtp","num_speculative_tokens":3}'}
start_el() {  # $1 = S | M
  local n=$1 gpu port model util; local -a extra=()
  if [ $n = S ]; then gpu=6; port=$PORT_S_EL; model=Qwen3.6-35B-A3B; util=$S_UTIL
  else gpu=7; port=$PORT_M_EL; model=$M_MODEL; util=$M_UTIL; [ -n "$M_SPEC" ] && extra=(--speculative-config "$M_SPEC"); fi
  if ! up $port; then log "starting ${n}_el gpu$gpu :$port $model util $util ${extra[*]}"
    setsid nohup $E/serve_elastic_tier.sh $gpu $port $MODELS/$model $n $util "${extra[@]}" > $L/serve_${n}_el.log 2>&1 &
    echo $! > $P/${n}_el.pid; fi; }

case "${1:-status}" in
start_pool)
  used=$(nvidia-smi -i 6,7 --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  if ! up $PORT_L_EL && [ "$used" -gt 2000 ]; then log "ABORT: GPUs 6-7 not free ($(gpu67)); free them first"; exit 1; fi
  free -g | head -2 | tee -a $L/elastic_sh.log
  if ! up $PORT_L_EL; then log "starting L_el (util $L_UTIL)"; $E/serve_elastic_large.sh 6,7 $PORT_L_EL symbiosys_large_el $L_UTIL >> $L/elastic_sh.log 2>&1
    wait_up $PORT_L_EL 1500 || exit 1; fi
  sleeping $PORT_L_EL | grep -q '"is_sleeping": *true' || prepay_and_sleep $PORT_L_EL
  log "L_el asleep; GPU6-7: $(gpu67)"
  for x in S M; do start_el $x; done
  wait_up $PORT_S_EL 1200 & w1=$!; wait_up $PORT_M_EL 1200 & w2=$!; wait $w1 && wait $w2 || exit 1
  for port in $PORT_S_EL $PORT_M_EL; do sleeping $port | grep -q '"is_sleeping": *true' || prepay_and_sleep $port; done
  log "pool ready (all asleep); GPU6-7: $(gpu67)"; free -g | head -2 | tee -a $L/elastic_sh.log;;
restart_el)  # ./elastic.sh restart_el M : stop + start + prepay + asleep for one elastic S/M replica (gateway must see it ASLEEP)
  n=${2:?S or M}; port=$([ $n = S ] && echo $PORT_S_EL || echo $PORT_M_EL)
  kill_pg $P/${n}_el.pid; sleep 3; start_el $n; wait_up $port 1200 || exit 1
  sleeping $port | grep -q '"is_sleeping": *true' || prepay_and_sleep $port
  log "${n}_el restarted and asleep; GPU6-7: $(gpu67)";;
start_gw)
  if [ -f $P/gateway.pid ] && kill -0 $(cat $P/gateway.pid) 2>/dev/null; then log "gateway already running"; else
    setsid nohup $PY $E/gateway.py --config $CFG ${GW_ARGS:-} > $L/gateway.out 2>&1 & echo $! > $P/gateway.pid
    sleep 3; log "gateway pid $(cat $P/gateway.pid) args='${GW_ARGS:-}'"; fi
  curl -s -m 5 http://127.0.0.1:$PORT_GW_CONTROL/status | head -c 600; echo;;
start) $0 start_pool && $0 start_gw;;
stop_gw) kill_pg $P/gateway.pid; log "gateway stopped";;
stop)
  $0 stop_gw; kill_pg $P/S_el.pid; kill_pg $P/M_el.pid; sudo docker rm -f symbiosys_large_el >/dev/null 2>&1
  log "pool stopped; GPU6-7: $(gpu67)";;
status)
  for p in $PORT_GW_S $PORT_GW_M $PORT_GW_L $PORT_S_EL $PORT_M_EL $PORT_L_EL; do printf "%s:%s " $p $(up $p && echo up || echo DOWN); done; echo
  for p in $PORT_S_EL $PORT_M_EL $PORT_L_EL; do printf ":%s %s  " $p "$(sleeping $p)"; done; echo
  echo "GPU6-7: $(gpu67)"; free -g | head -2
  curl -s -m 5 http://127.0.0.1:$PORT_GW_CONTROL/status | $PY -c 'import json,sys; d=json.load(sys.stdin); print("autoscaler",d["autoscaler"],"proactive",d["proactive"]); [print(m, p["awake"], [(r["name"],r["state"],r["est_load"]) for r in p["replicas"]]) for m,p in d["pools"].items()]' 2>/dev/null || echo "gateway control :$PORT_GW_CONTROL not answering";;
*) sed -n 2,11p $0;;
esac
