#!/bin/bash
# Judge model: Qwen3-32B (the BrowseComp-Plus official judge; also parses TravelPlanner plans). Shares a GPU with the search service.
# usage: serve_judge.sh [gpu=2]
. "$(dirname "$0")/../configs/env.sh"
. "$VLLM_VENV/bin/activate"
export CUDA_VISIBLE_DEVICES=${1:-2} VLLM_ENGINE_READY_TIMEOUT_S=3600
exec vllm serve "$MODELS/Qwen3-32B" --served-model-name judge --port "$PORT_JUDGE" --max-model-len 40960 \
  --gpu-memory-utilization 0.55 --enable-prefix-caching --reasoning-parser qwen3
