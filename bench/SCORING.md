# Scoring

Every system is scored by the same per-case scorer; the reported number is the mean over the 100 eval ids.

| App | Metric | Rule |
|---|---|---|
| bcp | accuracy | official BrowseComp-Plus judge prompt and parser (`scripts_evaluation/evaluate_run.py`), judge = Qwen3-32B served as `judge` (`BCP_JUDGE_URL`, default `http://127.0.0.1:8105/v1`), thinking off, temperature 0, max_tokens 2048; empty answer = wrong. Verdicts are cached next to each output keyed by answer hash and judge config. |
| hotpotqa | F1 | AFlow `HotpotQABenchmark` normalisation and token F1 on the whole answer; text up to the last `</think>` and one leading "Answer:" label are dropped. EM is reported alongside. |
| foqa | loose accuracy | official `fanoutqa.eval.string.answer_in_text`; score = loose, pass = strict. |
| humaneval_pro | pass@1 | official CodeEval-Pro extraction and sanitisation, HF `code_eval` execution (3 s timeout); pass = raw or sanitised variant passes. Interpreter `CODEPRO_EVAL_PYTHON` (Python 3.10). |
| bcb | pass@1 | official BigCodeBench sanitize + calibrated stub + `untrusted_check` (240 s); default runs in the official evaluation Docker image (`BCBH_MODE=docker`), or locally with `BCB_EVAL_PYTHON` (Python 3.10). `bcb/ctrl.py` checks canonical solutions pass and empty/stub answers fail. |
| tp | final pass rate | plan text parsed to JSON by Qwen3-32B (`judge`, thinking off, temperature 0) with the official TravelPlanner parsing prompt; official commonsense and hard-constraint checkers; aggregation = line-for-line port of the official `eval_score()`. `tp_score_server.py` gives the same per-item quantities (final, micro) as a service for offline learning. |
