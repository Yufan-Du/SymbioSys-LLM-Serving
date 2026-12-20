#!/bin/bash
# FanOutQA (https://github.com/zhudotexe/fanoutqa @989f4c4, package v1.3.0): dev set fanout-final-dev.json (310 questions).
# Offline-learning and evaluation ids are in bench/splits/{offline,eval}/foqa.txt (disjoint; drawn from the dev set by
# bench/foqa/make_split.py, seed 20261014, stratified by primary category).
# Scoring: official rule-based fanoutqa.eval.string.answer_in_text (loose accuracy; bench/foqa/foqa_common.py). No LLM judge.
# Wikipedia tool shared by every system (bench/foqa/foqa_tools.py, port 8095): kiwix-serve 3.8.2 on port 8888 serving the FanOutQA
#   epoch snapshot wikipedia_en_all_nopic_2023-09.zim (~50 GB, https://download.kiwix.org/zim/wikipedia/).
# Licence: fanoutqa is MIT; Wikipedia text is CC BY-SA 4.0; kiwix-tools is GPL-3.0 (not vendored).
source "$(dirname "$0")/../common.sh"; need "$PYTHON" git
D="$DATA/fanoutqa"; mkdir -p "$D"
clone_at https://github.com/zhudotexe/fanoutqa.git 989f4c40d9deea1ecb0897d7a17a9c0fe20d5c33 "$D/repo"
cp -n "$D/repo/fanoutqa/data/fanout-final-dev.json" "$D/fanout-final-dev.json"; sha "$D/fanout-final-dev.json"
ZIM="${FOQA_ZIM:-$D/wikipedia_en_all_nopic_2023-09.zim}"
if [ ! -s "$ZIM" ]; then
  cat <<MSG
NEXT (manual, large): download wikipedia_en_all_nopic_2023-09.zim from https://download.kiwix.org/zim/wikipedia/ to $ZIM,
install kiwix-tools 3.8.2 and run:
  kiwix-serve --port 8888 $ZIM &
  \$SYMBIOSYS_WORK/venvs/fanoutqa/bin/python bench/foqa/foqa_tools.py 8095   # venv: bench/envs/fanoutqa-tools.txt
MSG
fi
verify foqa
