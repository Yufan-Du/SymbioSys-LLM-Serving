#!/bin/bash
# Medium tier: Qwen3.8-27B-FP8 with MTP speculative decoding (3 draft tokens). Other flags as serve_small.sh.
# usage: serve_medium.sh [gpu=1] [port=$PORT_M]
. "$(dirname "$0")/../configs/env.sh"
GPUS=${1:-1}; PORT=${2:-$PORT_M}
. "$VLLM_VENV/bin/activate"
export CUDA_VISIBLE_DEVICES=$GPUS NCCL_NVLS_ENABLE=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_USE_DEEP_GEMM=0
exec vllm serve "$MODELS/Qwen3.8-27B-FP8" --served-model-name M --port "$PORT" --tensor-parallel-size 1 \
  --max-model-len 131072 --gpu-memory-utilization 0.90 --enable-prefix-caching \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --max-num-seqs 256 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
