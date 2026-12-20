#!/bin/bash
# Official BrowseComp-Plus MCP retrieval server (searcher/mcp_server.py; search + the official get_document tool): faiss index over Qwen3-Embedding-8B,
# k=5, 512-token snippets, SSE transport at /mcp. pyserini needs Java 21. Shares GPU2 with the search service and the judge.
# BCP_ATTN=sdpa: use SDPA attention when flash_attn is not installed (see bench/patches/browsecomp_plus.diff).
. "$(dirname "$0")/../configs/env.sh"
P=$WORK/pids; mkdir -p "$P"
cd "$BCP_DIR" || exit 1
export JAVA_HOME=${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}; export PATH=$JAVA_HOME/bin:$PATH
export CUDA_VISIBLE_DEVICES=${MCP_GPU:-2} BCP_ATTN=sdpa HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nohup .venv/bin/python searcher/mcp_server.py --searcher-type faiss --index-path "indexes/qwen3-embedding-8b/corpus.shard*.pkl" \
  --model-name "Qwen/Qwen3-Embedding-8B" --normalize --get-document --port "$PORT_MCP_GETDOC" > "$LOGS/mcp_$PORT_MCP_GETDOC.log" 2>&1 &
echo $! > "$P/mcp_$PORT_MCP_GETDOC.pid"
