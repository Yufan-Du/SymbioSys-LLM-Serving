#!/bin/bash
# Bring up the full serving stack of the paper's GPU experiments on one 8-GPU node.
#   GPU0   S  Qwen3.6-35B-A3B                       :$PORT_S       (vllm/serve_small.sh)
#   GPU1   M  Qwen3.8-27B-FP8 + MTP                 :$PORT_M       (vllm/serve_medium.sh)
#   GPU2   BrowseComp-Plus search :$PORT_SEARCH, judge Qwen3-32B :$PORT_JUDGE, official MCP servers :$PORT_MCP/:$PORT_MCP_GETDOC
#   GPU3   free
#   GPU4-5 L  Qwen3.8-Flash-Next-FP8, TP2           :$PORT_L       (vllm/serve_large.sh, docker)
#   GPU6-7 elastic replicas S_el / M_el / L_el in vLLM sleep mode (gateway/elastic.sh), woken by the gateway autoscaler
#   CPU    gateway :$PORT_GW_S-:$PORT_GW_L (+ control :$PORT_GW_CONTROL), thinking-off chat shims :$PORT_SHIM_S-:$PORT_SHIM_L2,
#          Fixed (L) router :$PORT_FIXED_L
# usage: start_all.sh [start|stop|status]
. "$(dirname "$0")/configs/env.sh"
S="$ROOT/serving"; P="$WORK/pids"; mkdir -p "$P" "$LOGS"
up(){ curl -s -m 5 "localhost:$1/v1/models" 2>/dev/null | grep -q '"id"'; }
waitport(){ for i in $(seq 1 240); do up "$1" && { echo "$1 up $(date -u +%T)"; return 0; }; sleep 15; done; echo "$1 TIMEOUT"; return 1; }
status(){
  for p in $PORT_S $PORT_M $PORT_L $PORT_JUDGE $PORT_GW_S $PORT_GW_M $PORT_GW_L $PORT_SHIM_S $PORT_SHIM_M $PORT_SHIM_L $PORT_FIXED_L; do
    printf "%s " "$p"; up "$p" && echo up || echo DOWN; done
  printf "%s " "$PORT_SEARCH"; curl -s -m 5 "localhost:$PORT_SEARCH/stats" >/dev/null && echo up || echo DOWN
  for p in $PORT_MCP $PORT_MCP_GETDOC; do printf "%s " "$p"; (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null && echo up || echo DOWN; done
}
stopall(){
  [ -f "${BG_DIR:-$WORK/background}/ACTIVE" ] && bash "$S/load/bg_ctl.sh" stop
  pkill -f "background_load[g]en.py" 2>/dev/null
  bash "$S/shims/start_fixed_router.sh" stop
  for f in shim mcp_$PORT_MCP mcp_$PORT_MCP_GETDOC; do [ -f "$P/$f.pid" ] && kill "$(cat "$P/$f.pid")" 2>/dev/null; rm -f "$P/$f.pid"; done
  bash "$S/gateway/elastic.sh" stop
  G=""; for n in S M judge search; do [ -f "$P/$n.pid" ] && { G="$G $(cat "$P/$n.pid")"; kill -- -"$(cat "$P/$n.pid")" 2>/dev/null; }; rm -f "$P/$n.pid"; done
  sleep 15; for g in $G; do kill -9 -- -"$g" 2>/dev/null; done
  sudo docker rm -f symbiosys_large 2>/dev/null
}
case "${1:-start}" in stop) stopall; exit;; status) status; exit;; esac
setsid nohup "$S/vllm/serve_small.sh" 0 "$PORT_S" "$MODELS/Qwen3.6-35B-A3B" S 1 > "$LOGS/serve_S.log" 2>&1 < /dev/null & echo $! > "$P/S.pid"
setsid nohup "$S/vllm/serve_medium.sh" 1 "$PORT_M" > "$LOGS/serve_M.log" 2>&1 < /dev/null & echo $! > "$P/M.pid"
setsid nohup "$S/vllm/serve_search.sh" 2 "$PORT_SEARCH" > "$LOGS/search.log" 2>&1 < /dev/null & echo $! > "$P/search.pid"
"$S/vllm/serve_large.sh" 4,5 "$PORT_L" symbiosys_large > "$LOGS/serve_L.log" 2>&1
# GPU2 order: search service first, then the judge, then the MCP servers
for i in $(seq 1 60); do curl -s -m 5 "localhost:$PORT_SEARCH/stats" > /dev/null 2>&1 && break; sleep 10; done
setsid nohup "$S/vllm/serve_judge.sh" 2 > "$LOGS/serve_judge.log" 2>&1 < /dev/null & echo $! > "$P/judge.pid"
waitport "$PORT_JUDGE"
bash "$S/shims/start_mcp.sh"; bash "$S/shims/start_mcp_getdoc.sh"
for port in $PORT_S $PORT_M $PORT_L; do waitport "$port"; done
# elastic replicas (asleep) + gateway, then the thinking-off shims and the Fixed (L) router on top of the gateway
bash "$S/gateway/elastic.sh" start
bash "$S/shims/start_shim.sh"; sleep 3
bash "$S/shims/start_fixed_router.sh" start; sleep 5
for port in $PORT_SHIM_S $PORT_SHIM_M $PORT_SHIM_L $PORT_FIXED_L; do waitport "$port"; done
status
echo ALL_UP
