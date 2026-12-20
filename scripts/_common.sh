# shared by scripts/*.sh
ROOT="${SYMBIOSYS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; WORK="${SYMBIOSYS_WORK:-$ROOT/work}"
export SYMBIOSYS_ROOT="$ROOT" SYMBIOSYS_WORK="$WORK"
DRY=0; for a in "$@"; do [ "$a" = "--dry-run" ] && DRY=1; done
mkdir -p "$WORK/logs" 2>/dev/null || true
run() { if [ "$DRY" = 1 ]; then echo "[dry-run] $*"; else echo "+ $*"; "$@"; fi; }
# the executor's AFlow runtime (symbiosys/aflow/setup.sh); installed once
need_aflow() { [ -d "${SYMBIOSYS_AFLOW_WS:-$WORK/aflow/installed_ws}/workspace" ] && [ -d "${SYMBIOSYS_AFLOW_DIR:-$WORK/upstream/AFlowPro}/.git" ] || run bash "$ROOT/symbiosys/aflow/setup.sh"; }
# the teacher proxy (symbiosys/teacher_proxy.py; ANTHROPIC_API_KEY or `ant auth login`)
need_teacher() { curl -s -m 3 "${SYMBIOSYS_TEACHER_URL:-http://127.0.0.1:8340}/" > /dev/null 2>&1 || run bash -c "nohup python3 '$ROOT/symbiosys/teacher_proxy.py' > '$WORK/logs/teacher_proxy.log' 2>&1 &"; }
