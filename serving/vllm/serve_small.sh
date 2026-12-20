#!/bin/bash
# Serve one tier with vLLM (used for the small model and as the generic tier launcher).
# usage: serve_small.sh <gpu_list> <port> <model_dir> <served_name> [tp]
#   e.g. serve_small.sh 0 $PORT_S $MODELS/Qwen3.6-35B-A3B S 1
. "$(dirname "$0")/../configs/env.sh"
GPUS=$1; PORT=$2; MODEL=$3; NAME=$4; TP=${5:-1}
. "$VLLM_VENV/bin/activate"
export CUDA_VISIBLE_DEVICES=$GPUS NCCL_NVLS_ENABLE=0 VLLM_ENGINE_READY_TIMEOUT_S=3600
exec vllm serve "$MODEL" --served-model-name "$NAME" --port "$PORT" --tensor-parallel-size "$TP" \
  --max-model-len 131072 --gpu-memory-utilization 0.90 --enable-prefix-caching \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --max-num-seqs 256
