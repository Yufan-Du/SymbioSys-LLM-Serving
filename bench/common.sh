#!/bin/bash
# Shared helpers for bench/<app>/prepare.sh (sourced, not executed).
# Downloads go to $SYMBIOSYS_WORK/data (default: <repo>/work/data). Scripts are idempotent and never print item text;
# each ends with bench/verify_items.py <app>, which checks the prepared items against bench/item_text_sha1.json.
set -euo pipefail
BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${SYMBIOSYS_ROOT:-$(cd "$BENCH_DIR/.." && pwd)}"
WORK="${SYMBIOSYS_WORK:-$ROOT/work}"
DATA="$WORK/data"; mkdir -p "$DATA"
PYTHON="${PYTHON:-python3}"
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
sha(){ for f in "$@"; do [ -f "$f" ] && printf "sha1 %s  %s\n" "$(sha1sum "$f" | cut -c1-40)" "$f"; done; return 0; }
need(){ for c in "$@"; do command -v "$c" >/dev/null 2>&1 || { echo "missing command: $c" >&2; exit 2; }; done; }
fetch(){ # fetch <url> <dest>  (skip if dest exists)
  if [ -s "$2" ]; then log "keep $2"; else log "download $1"; curl -L --fail --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; fi; sha "$2"; }
hf_get(){ # hf_get <repo_id> <path_in_repo> <dest> [dataset|model]
  if [ -s "$3" ]; then log "keep $3"; return 0; fi
  need "$PYTHON"
  "$PYTHON" - "$1" "$2" "$3" "${4:-dataset}" <<'EOF'
import sys, shutil
from huggingface_hub import hf_hub_download   # pip install huggingface_hub
rid, path, dest, typ = sys.argv[1:5]
p = hf_hub_download(repo_id=rid, filename=path, repo_type=typ)
shutil.copyfile(p, dest); print("hf", rid, path, "->", dest)
EOF
  sha "$3"; }
clone_at(){ # clone_at <url> <commit> <dir>
  if [ -d "$3/.git" ]; then log "keep $3 ($(git -C "$3" rev-parse --short HEAD))"; else git clone -q "$1" "$3"; fi
  git -C "$3" checkout -q "$2"; log "$3 @ $(git -C "$3" rev-parse HEAD)"; }
link_data(){ # link_data <app_dir> <src> <name>: expose prepared data where the loaders look (bench/<app>/data/<name>; git-ignored)
  mkdir -p "$BENCH_DIR/$1/data"; ln -sfn "$2" "$BENCH_DIR/$1/data/$3"; }
verify(){ (cd "$ROOT" && "$PYTHON" bench/verify_items.py "$1"); }
