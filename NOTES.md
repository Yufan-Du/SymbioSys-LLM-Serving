# Release notes: differences from the code that produced the paper

The code in this repository is the code that produced the paper's results, cleaned for release: comments and docstrings
were rewritten, internal names and paths were replaced by descriptive public ones, and code paths that were never enabled
in the paper's runs were removed. This file lists every change that goes beyond renaming. None of the changed paths below
was re-run end to end after the change; the checks that were run are CPU-only (see "What was checked").

## Teacher model access (Stage I and Stage II learners)

- The learners call the teacher (Claude Opus 5.5) through a local OpenAI-compatible proxy at
  `http://127.0.0.1:8340/job/<tag>/v1/chat/completions`. For the paper this proxy forwarded requests to a cloud-provider
  endpoint. `symbiosys/teacher_proxy.py` is a new implementation of the same proxy on the official `anthropic` SDK
  (`anthropic.Anthropic()`, `ANTHROPIC_API_KEY` or `ant auth login`), model `claude-opus-5-5`.
- Request mapping is the same as before: sampling parameters are dropped (the model rejects them), thinking is adaptive,
  effort `high` (`SYMBIOSYS_TEACHER_EFFORT`), `max_tokens` passed through (default 32000, cap 64000), system messages
  become the system prompt, no assistant prefill, streamed internally and returned as one message.
- No server-side refusal fallback is configured: a refusal is returned as `finish_reason = "content_filter"`, as before,
  so that the teacher model never changes silently.
- **Not re-run end to end.** The learners themselves are unchanged apart from the URL path (`/job/stage1_<app>`,
  `/job/stage2`).

## Prompt text shown to models

- `experience/stage2/guide.md` (the guide shown to the online composer): the first line (title) and one sentence that
  described how the file was derived were replaced by a plain title. The rest of the text is byte-identical to the guide
  used in the paper's runs.
- `symbiosys/stage1/menu.py`: an internal version tag "(vX.Y) " was removed from one step description in the step menu
  shown to the teacher.
- `symbiosys/stage2/examiner_prompt.md`: internal version names were replaced by "Stage I" and a process term was removed from two lines of the examiner prompt.

## Learned experience

- `experience/<app>/stage1.json` are byte-identical to the frozen Stage I states used in the paper (md5s are recorded in
  `experience/stage2/stage2_state.json`).
- `experience/stage2/stage2_state.json` keeps the artefacts read at run time (serving-state table specification, composer
  pool, composer output cap; per-application rules and prompt variants, which are empty) and drops the learning history and
  an interpretation-guide artefact that the online runtime does not read (the runtime reads `experience/stage2/guide.md`).
- `capability_table.json` and `idle_refs.json` are unchanged.

## Removed code paths

- Stage I learner: later experimental learner variants that were never used for the released states (their switches were
  off in every paper run) were removed by partial evaluation with the switches set to off; the remaining code is the
  learner that produced the frozen states. Helper modules used only by those variants were removed.
- Stage II learner: the file locks and gate files that coordinated it with other jobs on a shared machine were removed;
  the M-busy background concurrency is now an environment variable (`SYMBIOSYS_S2_M_CONC`, default 64 as calibrated for the paper) instead of a calibration file.
- Wrapper scripts no longer verify md5 pins of state files against a deployment map; they read the files in `experience/`.
- Online harness: only the SymbioSys entry point and the fixed serving backend remain (`harness/common/sys_backend.py`);
  the replay, deadlines, idle check and scoring are unchanged.

## Layout changes

- The AFlow runtime the executor imports (operator templates, dataset adapters, prompt public-test parser, leak gate and
  the patches applied to upstream AFlow) lives in `symbiosys/aflow/`; `symbiosys/aflow/setup.sh` clones upstream AFlow at
  the pinned commit, applies the patches and installs the templates. The code is the same as in the paper's runs; only
  import paths and default directories changed.
- The Stage I leak lists contain strings from the offline items and are not distributed; `symbiosys/aflow/build_leak_lists.py`
  builds them locally (`scripts/learn_stage1.sh` does this if a list is missing).
- Data paths in the learners point at `bench/<app>/data` (filled by `bench/<app>/prepare.sh`) and `$SYMBIOSYS_WORK`.

## Idle per-step tier A/B measurement (Stage I -> Stage II)

- `symbiosys/stage1/measure.py` (+ `scripts/measure_stage1.sh`) is the per-step tier A/B measurement that produced the
  tables Stage II read, ported from the Stage I learner's A/B command and its helpers (output-cap floors, compensated-form
  cells with two human-written digest seed prompts, predicted-JCT model `symbiosys/stage1/jct_model.py`). Only names,
  paths and comments changed, with one difference: the paper priced the predicted JCT of a cell against a shared load
  specification built from the same Stage I states' static runs; the port prices it against the r0 runs of the
  applications measured so far (`measure_stage1.sh all` measures all six r0 first). This affects only the predicted-JCT
  column (shown to the Stage II examiner), not pass/score, flips or the capability table.
- Check: replaying the port on the paper's own A/B case outputs (CPU only, no model calls) reproduces every pass, score,
  delta, flip count and token mean of the original tables; the S caps match when the floors are taken from r0 as in a
  fresh run; predicted JCT differs by at most 20 s/task (BrowseComp-Plus and TravelPlanner cells; pricing set).
  **The port was not run end to end on GPUs.**
- `experience/<app>/tier_ab.{json,md}` are the paper's tables. The only change: `start_state` now names the shipped state
  (`experience/<app>/stage1.json`, byte-identical to the state measured). `stage2/build_capability_table.py` run on the
  paper's Stage II runs with these files reproduces `experience/stage2/capability_table.json` byte for byte.
- `scripts/learn_stage2.sh` uses `$SYMBIOSYS_WORK/runs/stage1_tier_ab/<app>/` when present and the shipped tables
  otherwise, points the learner at the shipped idle references (`experience/stage2/idle_refs.json`, the paper's calibration)
  unless `$SYMBIOSYS_WORK/idle_refs.json` exists, and builds the capability table after learning.

## What was checked (CPU only)

`py_compile` of every module, import of the modules that do not need the AFlow runtime, template validation of every
shipped Stage I state, rendering of a synthetic serving-state table, `bash -n` of every wrapper, `--help` and `--dry-run`
of the entry scripts, and `pytest`. No GPU, model or teacher call was made.

## Wording

- `symbiosys/stage2/stage2_state.py`: the seed-guide text names its origin as "human-specified bands" (wording only).
