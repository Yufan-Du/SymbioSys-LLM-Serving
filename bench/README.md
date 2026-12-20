# Benchmarks

Six applications. The repository ships no item text: each `prepare.sh` downloads the public release into
`$SYMBIOSYS_WORK/data/<app>` (default `work/data/<app>`), links it to `bench/<app>/data/` (git-ignored) and ends with
`bench/verify_items.py <app>`, which checks the prepared items against the sha1 values in `item_text_sha1.json`.

| App | Name in the paper | Prepare | Loader | Scorer | Upstream |
|---|---|---|---|---|---|
| bcp | BrowseComp-Plus | `bash bench/bcp/prepare.sh` | `bcp/get_task.py` | `bcp/eval_case.py` (+ `verdict_cache.py`) | texttron/BrowseComp-Plus @0469490 |
| hotpotqa | HotpotQA | `bash bench/hotpotqa/prepare.sh` | `hotpotqa/get_task.py` | `hotpotqa/eval_case.py` | AFlow data archive @3f45721, HotpotQA train |
| foqa | FanOutQA | `bash bench/foqa/prepare.sh` | `foqa/get_task.py` | `foqa/eval_case.py` | zhudotexe/fanoutqa @989f4c4 |
| humaneval_pro | HumanEval-Pro | `bash bench/codepro/prepare.sh` | `codepro/get_task.py` | `codepro/eval_case.py` | CodeEval-Pro/CodeEval-Pro @36f292e |
| bcb | BigCodeBench | `bash bench/bcb/prepare.sh` | `bcb/get_task.py` | `bcb/eval_case.py` | bigcode-project/bigcodebench @09dd993 |
| tp | TravelPlanner | `bash bench/tp/prepare.sh` | (MASFly/TravelPlanner loaders) | `tp/evaluate.py`, `tp/tp_score_server.py` | OSU-NLP-Group/TravelPlanner @e52c87f |

BrowseComp-Plus queries are distributed encrypted and must not be posted in plain text; `bcp/prepare.sh` clones the
official release and runs its decryption script locally.

Tool services used by the agents: `tp/tp_tools_server.py` (port 8096; scorer 8097), `foqa/foqa_tools.py` (8095, Wikipedia
snapshot via kiwix), BrowseComp-Plus search server (8091, from the upstream repo with `bench/patches/browsecomp_plus.diff`).

## Splits

`splits/offline/<app>.txt` (20 ids per app) is the only data any system learns or calibrates on; `splits/eval/<app>.txt`
(100 ids per app) is the reported test set. The two are disjoint; for hotpotqa and tp the offline ids come from the
public train split. Files hold ids only.

Licences: see the header of each `prepare.sh` (nothing is re-hosted here). Scoring rules: [SCORING.md](SCORING.md).
