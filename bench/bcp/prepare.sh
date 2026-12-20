#!/bin/bash
# BrowseComp-Plus (BCP): fixed web-document corpus + dense retriever + LLM judge.
# Upstream: https://github.com/texttron/BrowseComp-Plus @ 046949032b0328319cc9a02663a759ec601d9402 (cloned to $WORK/upstream/BrowseComp-Plus).
# IMPORTANT: the BrowseComp-Plus authors ask that the queries not be posted in plain text. Obtain and decrypt them with the
# official release scripts; this repository and its results contain query ids only.
# Pieces (all from the upstream README; nothing is re-hosted here):
#   1. repo clone at the pinned commit + bench/patches/browsecomp_plus.diff (env BCP_ATTN overrides attn_implementation; we ran
#      with sdpa because flash_attn was not installed).
#   2. queries: <repo>/data/browsecomp_plus_decrypted.jsonl (fields query_id, query, answer), decrypted with the upstream script.
#      bench/bcp/get_task.py builds the official QUERY_TEMPLATE (search + get_document variant, search_agent/prompts.py).
#   3. corpus + dense index: Qwen3-Embedding-8B faiss index (prebuilt on Hugging Face per the upstream README, or built with the
#      upstream searcher scripts), served by the search service in serving/ (GET /search?q&k=5, GET /doc?id) on port 8091.
#   4. judge: Qwen3-32B (the official BCP judge model) served by vLLM as model "judge" on port 8105; bench/bcp/eval_case.py sends
#      the official judge prompt with enable_thinking=False, temperature 0, max_tokens 2048.
# Licence: see the upstream LICENSE; the queries derive from OpenAI BrowseComp.
source "$(dirname "$0")/../common.sh"; need "$PYTHON" git
UP="$WORK/upstream"; mkdir -p "$UP" "$DATA/browsecomp_plus"
clone_at https://github.com/texttron/BrowseComp-Plus.git 046949032b0328319cc9a02663a759ec601d9402 "$UP/BrowseComp-Plus"
if git -C "$UP/BrowseComp-Plus" apply --check "$ROOT/bench/patches/browsecomp_plus.diff" 2>/dev/null; then
  git -C "$UP/BrowseComp-Plus" apply "$ROOT/bench/patches/browsecomp_plus.diff"; log "applied bench/patches/browsecomp_plus.diff"
else log "patch already applied or does not apply cleanly (check manually)"; fi
cat <<MSG
NEXT (manual, per the upstream README):
  a. create the upstream venv ($WORK/venvs/browsecomp_plus; bench/envs/browsecomp-plus.txt lists the versions we used, Python 3.10)
  b. decrypt the queries -> $UP/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl
  c. download or build the Qwen3-Embedding-8B index -> $UP/BrowseComp-Plus/indexes/qwen3-embedding-8b/
  d. judge weights Qwen/Qwen3-32B -> \$SYMBIOSYS_MODELS/Qwen3-32B; start the search service and the judge (serving/)
MSG
ln -sfn "$UP/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl" "$DATA/browsecomp_plus/browsecomp_plus_decrypted.jsonl"
if [ -s "$DATA/browsecomp_plus/browsecomp_plus_decrypted.jsonl" ]; then verify bcp; else log "decrypted queries not present yet; re-run after step b"; fi
