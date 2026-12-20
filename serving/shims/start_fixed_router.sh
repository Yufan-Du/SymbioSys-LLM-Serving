#!/bin/bash
# "Fixed (L)" endpoint: one vLLM production-stack router (vllm-router, static discovery, documented default routing logic
# roundrobin) on $PORT_FIXED_L whose backends are the thinking-off shims; a request for model "L" goes to the L shims.
# Requires a production-stack checkout in $UPSTREAM/production-stack installed into $SERVE_VENV (see serving/README.md).
# usage: start_prodstack_sets.sh [start|stop]
. "$(dirname "$0")/../configs/env.sh"
P=$WORK/pids; mkdir -p "$P"; PID=$P/prodstack_$PORT_FIXED_L.pid
if [ "${1:-start}" = stop ]; then [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"; exit 0; fi
if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "$PORT_FIXED_L already running"; exit 0; fi
cd "$UPSTREAM/production-stack" || exit 1
nohup "$SERVE_VENV/bin/vllm-router" --host 127.0.0.1 --port "$PORT_FIXED_L" \
  --service-discovery static \
  --static-backends "http://127.0.0.1:$PORT_SHIM_S,http://127.0.0.1:$PORT_SHIM_M,http://127.0.0.1:$PORT_SHIM_L,http://127.0.0.1:$PORT_SHIM_L2" \
  --static-models "S,M,L,L" \
  --static-model-types "chat,chat,chat,chat" \
  --log-stats --log-stats-interval 10 --engine-stats-interval 10 --request-stats-window 10 \
  --routing-logic roundrobin > "$LOGS/prodstack_$PORT_FIXED_L.log" 2>&1 &
echo $! > "$PID"; echo "started $PORT_FIXED_L pid $!"
