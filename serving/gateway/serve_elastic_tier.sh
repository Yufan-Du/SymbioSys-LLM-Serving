#!/bin/bash
# Elastic S/M replica: same vLLM build and flags as the base tier launch plus sleep mode
# (VLLM_SERVER_DEV_MODE=1 exposes /sleep, /wake_up, /is_sleeping; --enable-sleep-mode).
# usage: serve_elastic_tier.sh <gpu> <port> <model_dir> <served_name> [gpu_mem_util=0.90] [extra vllm args...]
. "$(dirname "$0")/../configs/env.sh"
GPUS=$1; PORT=$2; MODEL=$3; NAME=$4; UTIL=${5:-0.90}; shift 5 2>/dev/null || shift $#
. "$VLLM_VENV/bin/activate"
export CUDA_VISIBLE_DEVICES=$GPUS NCCL_NVLS_ENABLE=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_SERVER_DEV_MODE=1 VLLM_USE_DEEP_GEMM=0
exec vllm serve "$MODEL" --served-model-name "$NAME" --port "$PORT" --tensor-parallel-size 1 \
  --max-model-len 131072 --gpu-memory-utilization "$UTIL" --enable-prefix-caching \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --max-num-seqs 256 --enable-sleep-mode "$@"
