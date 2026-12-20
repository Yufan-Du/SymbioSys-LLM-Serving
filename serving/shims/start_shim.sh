#!/bin/bash
# Start the chat shim (chat_shim.py) on the thinking-off port set: budget 0 = chat_template_kwargs.enable_thinking=false.
#   $PORT_SHIM_S -> S gateway, $PORT_SHIM_M -> M gateway, $PORT_SHIM_L and $PORT_SHIM_L2 -> L gateway.
# One JSON line per fallback/continuation goes to $LOGS/shim_fallback.jsonl.
. "$(dirname "$0")/../configs/env.sh"
P=$WORK/pids; mkdir -p "$P"
G=http://127.0.0.1
nohup "$SERVE_VENV/bin/python" "$ROOT/serving/shims/chat_shim.py" \
  --map "$PORT_SHIM_S=$G:$PORT_GW_S@0" --map "$PORT_SHIM_M=$G:$PORT_GW_M@0" \
  --map "$PORT_SHIM_L=$G:$PORT_GW_L@0" --map "$PORT_SHIM_L2=$G:$PORT_GW_L@0" \
  --fallback-log "$LOGS/shim_fallback.jsonl" > "$LOGS/shim.log" 2>&1 &
echo $! > "$P/shim.pid"
