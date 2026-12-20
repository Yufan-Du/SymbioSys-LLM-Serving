#!/bin/bash
# AFlow runtime used by the SymbioSys executor (its operators, formatter and async LLM client).
#  1. clone AFlow (https://github.com/FoundationAgents/AFlow, MIT) at commit 3f45721 into $SYMBIOSYS_AFLOW_DIR
#     (default $SYMBIOSYS_WORK/upstream/AFlowPro) and apply patches/aflow_runtime.diff (uniform LLM client from
#     harness/common, scenario sentence as system prompt, explicit max_tokens, per-call log, public tests parsed from the
#     prompt) and patches/aflow_workspace_templates.diff (uniform 30 s code-execution timeout);
#  2. write its model config (executor model "L"; harness/common/sys_backend.py rewrites the URL to the serving stack);
#  3. install the per-application operator templates (templates/<app>/) as $SYMBIOSYS_WORK/aflow/installed_ws/workspace/<DS>/.
#  4. create the venv $SYMBIOSYS_WORK/venvs/aflow (Python 3.10, requirements-aflow.txt) unless it exists.
# Idempotent.  usage: bash symbiosys/aflow/setup.sh
ROOT="${SYMBIOSYS_ROOT:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)}"; WORK="${SYMBIOSYS_WORK:-$ROOT/work}"
set -euo pipefail
H="$ROOT/symbiosys/aflow"; A=${SYMBIOSYS_AFLOW_DIR:-$WORK/upstream/AFlowPro}; W=${SYMBIOSYS_AFLOW_WS:-$WORK/aflow/installed_ws}/workspace
if [ ! -d "$A/.git" ]; then
  git clone https://github.com/FoundationAgents/AFlow.git "$A" && git -C "$A" checkout -q 3f45721
  (cd "$A" && patch -p1 < "$H/patches/aflow_runtime.diff" && patch -p1 < "$H/patches/aflow_workspace_templates.diff")
fi
printf 'models:\n "L":\n   api_type: "openai"\n   base_url: "http://127.0.0.1:8202/v1"\n   api_key: "EMPTY"\n   temperature: 0\n' > "$A/config/config2.yaml"
for b in tp foqa bcp hotpotqa humaneval_pro bcb; do
  DS=$(${PYTHON:-python3} -c "import json; print(json.load(open('$H/templates/datasets.json'))['$b']['dataset'])")
  rm -rf "$W/$DS"; mkdir -p "$W/$DS/workflows/template"; cp "$H/templates/$b/"* "$W/$DS/workflows/template/"
  touch "$W/$DS/__init__.py" "$W/$DS/workflows/__init__.py"; echo "$b -> $DS"
done
V="$WORK/venvs/aflow"
[ -x "$V/bin/python" ] || { ${PYTHON310:-python3.10} -m venv "$V" && "$V/bin/pip" install -r "$H/requirements-aflow.txt"; }
echo "AFlow runtime ready: $A (templates in $W, venv $V)"
