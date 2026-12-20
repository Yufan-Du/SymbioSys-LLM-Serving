# harness/: replay, run and score an online run

| path | what |
|---|---|
| `run_experiment.sh` | One online run of SymbioSys (called by `scripts/run_online.sh`): idle check, 120 s idle, replay, thinking-budget stamp, gateway status before and after, scoring. |
| `replay/replay.py`, `replay/idlecheck.py` | Replay client. It launches each request at its arrival time in its own process group, with a 900 s per-request limit (`PER_REQ_CUTOFF_S`) and a 1200 s backstop (`GLOBAL_CUTOFF_S`). Before the run it checks that the stack is idle. |
| `common/rt_run.py` | Per-case wrapper that `symbiosys/online/run_one.sh` re-enters itself through: optional per-case deadline, PAR_FANOUT default, and meta (scenario/shim md5, backend, thinking budget, client rule). |
| `common/sys_backend.py` | Base URL and per-call model name of the serving stack (Fixed-L router, `serving/configs/ports.env`). |
| `common/uniform_client.py` | One LLM-client transport rule: 7200 s timeout, no re-send, one connect retry. |
| `scoring/score_run.py` (+ `tp_score.py`, `foqa_score.py`) | Quality per application. Requests that are cut or unfinished score 0. JCT counts a cut request as 900 s. Also reports the macro quality and latency. |
| `arrivals/` | Id-only arrival files (light / medium / heavy = 300 / 600 / 900 requests over 300 s; medium = the 600 evaluation items, light = the first 50 per application, heavy = medium + those 300 again as repeats) and `make_arrivals.py`, which reproduces light and heavy from medium exactly. |

```bash
scripts/run_online.sh medium --run-id medium_run1                   # -> $SYMBIOSYS_WORK/runs/medium_run1/{_replay.json,_score.txt,...}
python harness/scoring/score_run.py $SYMBIOSYS_WORK/runs/medium_run1   # re-score
```

The entry point is called as `<entry> <bench> <case_id> <out_json>`. It writes one JSON with at least `bench`, `case_id`, `status`
(`completed` or `error:...`), `answer_text`, and `calls` (per LLM call: `model` or `served_model`, `in`, `out`).
