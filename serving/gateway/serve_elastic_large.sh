#!/bin/bash
# Elastic L replica: same image, flags and env as vllm/serve_large.sh plus vLLM sleep mode (VLLM_SERVER_DEV_MODE=1 exposes
# /sleep, /wake_up, /is_sleeping; --enable-sleep-mode) and --restart no (an auto-restarted container would come up awake and
# collide with S_el/M_el on the same GPUs).
# usage: serve_elastic_large.sh [gpus=6,7] [port=$PORT_L_EL] [name=symbiosys_large_el] [gpu_mem_util=0.85]
. "$(dirname "$0")/../configs/env.sh"
GPUS=${1:-6,7}; PORT=${2:-$PORT_L_EL}; NAME=${3:-symbiosys_large_el}; UTIL=${4:-0.85}
sudo docker rm -f "$NAME" 2>/dev/null; sleep 3
sudo docker run -d --restart no --name "$NAME" --gpus "\"device=$GPUS\"" --ipc=host --shm-size 32g -p "$PORT":8000 \
  -v "$MODELS":/models -e NCCL_NVLS_ENABLE=0 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_SERVER_DEV_MODE=1 \
  "$L_IMAGE" \
  --model /models/Qwen3.8-Flash-Next-FP8 --served-model-name L --tensor-parallel-size 2 \
  --gpu-memory-utilization "$UTIL" --max-num-batched-tokens 16384 --max-num-seqs 256 --max-model-len 131072 --enable-prefix-caching \
  --no-enable-flashinfer-autotune --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-sleep-mode
