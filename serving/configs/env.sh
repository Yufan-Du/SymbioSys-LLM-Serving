# Common environment for serving/ and harness/ shell scripts. Source it:  . "$ROOT/serving/configs/env.sh"
# SYMBIOSYS_ROOT   repository root (default: derived from this file)
# SYMBIOSYS_WORK   everything not in git: venvs, upstream checkouts, model checkpoints, data, runs, logs (default $ROOT/work)
# SYMBIOSYS_MODELS model checkpoints (default $WORK/models)
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${SYMBIOSYS_ROOT:-$(cd "$_here/../.." && pwd)}"
WORK="${SYMBIOSYS_WORK:-$ROOT/work}"
MODELS="${SYMBIOSYS_MODELS:-$WORK/models}"
VENVS="$WORK/venvs"
UPSTREAM="$WORK/upstream"
LOGS="$WORK/logs"
RUNS="$WORK/runs"
PYTHON="${PYTHON:-python3}"
VLLM_VENV="${VLLM_VENV:-$VENVS/vllm}"            # vLLM 0.31.0 (S, M, judge, elastic S/M)
SERVE_VENV="${SERVE_VENV:-$VENVS/prodstack}"     # aiohttp + vllm-router (gateway, shims, Fixed (L) router)
BCP_DIR="${BCP_DIR:-$UPSTREAM/BrowseComp-Plus}"  # BrowseComp-Plus checkout with its .venv and faiss indexes
# Docker image for the large model (vLLM 0.31.0 build with Qwen3.8-Flash-Next support); set to your own image.
L_IMAGE="${L_IMAGE:-vllm/vllm-openai:v0.31.0}"
export SYMBIOSYS_ROOT="$ROOT" SYMBIOSYS_WORK="$WORK" SYMBIOSYS_MODELS="$MODELS"
. "$_here/ports.env"
mkdir -p "$LOGS" "$RUNS" 2>/dev/null || true
