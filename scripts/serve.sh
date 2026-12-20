#!/bin/bash
# Start / inspect / stop the GPU serving stack (S/M/L vLLM pools, elastic replicas, gateway + autoscaler, chat shims,
# Fixed (L) router, judge and BrowseComp-Plus retrieval). Needs 8 GPUs; see serving/README.md and serving/configs/.
# usage: scripts/serve.sh start|status|stop [--dry-run]
source "$(dirname "$0")/_common.sh" "$@"
case "${1:-}" in -h|--help|"") sed -n '2,4p' "$0"; exit 0 ;; esac
run "$ROOT/serving/start_all.sh" "$1"
