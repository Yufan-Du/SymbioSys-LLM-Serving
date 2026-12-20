#!/bin/bash
# BrowseComp-Plus retrieval service (faiss index over Qwen3-Embedding-8B embeddings of the official corpus) on one GPU.
# Needs the BrowseComp-Plus checkout ($BCP_DIR) with its .venv and the prebuilt indexes (see the BrowseComp-Plus README); pyserini needs Java 21.
# usage: serve_search.sh <gpu> [port=$PORT_SEARCH]
. "$(dirname "$0")/../configs/env.sh"
. "$BCP_DIR/.venv/bin/activate"
export JAVA_HOME=${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}; export PATH=$JAVA_HOME/bin:$PATH
export CUDA_VISIBLE_DEVICES=$1 BCP_ATTN=sdpa
exec python "$(dirname "$0")/search_service.py" --port "${2:-$PORT_SEARCH}" \
  --index-path "$BCP_DIR/indexes/qwen3-embedding-8b/corpus.shard*.pkl" --model-name Qwen/Qwen3-Embedding-8B --normalize
