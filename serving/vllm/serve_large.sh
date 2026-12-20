#!/bin/bash
# Large tier: Qwen3.8-Flash-Next-FP8, tensor parallel 2, MTP (3 draft tokens), FP8 indexer KV cache, in a vLLM docker image ($L_IMAGE).
# usage: serve_large.sh [gpus=4,5] [port=$PORT_L] [container_name=symbiosys_large]
. "$(dirname "$0")/../configs/env.sh"
GPUS=${1:-4,5}; PORT=${2:-$PORT_L}; NAME=${3:-symbiosys_large}
sudo docker rm -f "$NAME" 2>/dev/null
sudo docker run -d --restart unless-stopped --name "$NAME" --gpus "\"device=$GPUS\"" --ipc=host --shm-size 32g -p "$PORT":8000 \
  -v "$MODELS":/models -e NCCL_NVLS_ENABLE=0 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_PLE_CPU_OFFLOAD=1 \
  "$L_IMAGE" \
  --model /models/Qwen3.8-Flash-Next-FP8 --served-model-name L --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.85 --max-num-batched-tokens 16384 --max-num-seqs 256 --max-model-len 131072 --enable-prefix-caching \
  --no-enable-flashinfer-autotune --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
