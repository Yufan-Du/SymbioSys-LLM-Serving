<div align="center">

# SymbioSys

### Co-Adapting Agentic Workflows and LLM Serving Capacity

[![arXiv](https://img.shields.io/badge/arXiv-2612.32668-b31b1b.svg)](https://arxiv.org/abs/2612.32668)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**The official repository for SymbioSys.**

</div>

---

**SymbioSys** is a reasoning-guided LLM serving system that adapts agentic workflows to task requirements,
user preferences, and available serving resources. Multi-step workflows can solve increasingly complex tasks,
but they often incur high inference cost and long job completion times (JCT). Neither more nor less
computation is always better: the right workflow and model selection depend on task complexity, model
capabilities, costs, and latencies that vary with load. Existing approaches typically optimize workflows for
task quality and LLM serving for latency or cost separately. SymbioSys treats the workload demand that each
task requests and the serving resources that execute it as two interacting sides, and adapts them jointly.

<p align="center">
  <img src="docs/assets/overview.png" width="100%" alt="SymbioSys overview">
</p>
<p align="center"><em>
(a) Existing approaches use offline-fixed or agent-generated workflows. (b) SymbioSys learns reusable
experience offline to guide task-specific workflow adaptation online. (c) For a simple task, SymbioSys skips
unnecessary steps. For a multi-hop task under large-model congestion, HW-Router downgrades all three steps and
produces an incorrect answer, while SymbioSys keeps the large model for the critical evidence search and
adapts the other steps, giving a correct answer with lower latency.
</em></p>

## Highlights

- **GPU serving.** Across six applications (multi-hop QA, deep research, planning, and coding), SymbioSys
  matches or exceeds the best baseline's quality at every load level, with up to **2.5× lower mean JCT** than
  the fastest baseline.
- **Commercial APIs.** On Claude models, it approaches the quality of the best-performing model at up to
  **2.1× lower inference cost**.
- **Generality.** The gains hold across hardware settings (NVIDIA and AMD GPUs) and LLM families.
- **Lightweight online adaptation.** The experience is learned offline, so serving needs no online search and
  no model fine-tuning. The LLM composer adds about 2 s per task at medium load (6.6% of mean JCT).

## Results

<p align="center">
  <img src="docs/assets/end_to_end.png" width="62%" alt="End-to-end quality and JCT">
</p>
<p align="center"><em>
Task quality, mean JCT, and p95 JCT under light (300 requests), medium (600), and heavy (900) load. Baselines
combine workflow systems (ReAct, MetaGPT, AFlow, MASFly) with a fixed large model or a model router
(HW-Router, IRT-Router), plus the cross-layer optimizer Murakkab.
</em></p>

SymbioSys matches or exceeds every baseline's quality while achieving the lowest mean and p95 JCT at all
three load levels. Existing approaches often trade quality for latency. At medium load:

| System | Quality | Mean JCT |
|---|---:|---:|
| AFlow + Fixed (large model) | 63% | 205 s |
| AFlow + HW-Router | 60% | 85 s |
| Murakkab | 51% | 92 s |
| **SymbioSys** | **66%** | **34 s** |

### Adapting the workflow, not only the model

<p align="center">
  <img src="docs/assets/congestion_trace.png" width="62%" alt="Adaptation decisions under congestion">
</p>
<p align="center"><em>
Workflow adaptation under transient large-model congestion. The large-model pool is made busy for 120 s
(shaded). Bars show the number and types of adaptation decisions per 15 s window for the same request trace.
</em></p>

AFlow + HW-Router can only redirect model calls. SymbioSys can also adjust prompts and reasoning effort,
introduce verification, and reorganize workflow steps, and it does so when the large model becomes congested.
This flexibility matters: at medium load HW-Router moves more calls away from the large model than SymbioSys
(42% vs. 60% on the large model), yet its fixed workflow still gives lower quality (60% vs. 66%) and longer
JCT (85 s vs. 34 s).

## How it works

<p align="center">
  <img src="docs/assets/system.png" width="78%" alt="SymbioSys architecture">
</p>

SymbioSys learns reusable **experience** offline, once per application, and uses it to guide online decisions.

- **Stage I: workflow learning.** A teacher LLM explores effective workflows on a small set of offline tasks
  and learns a workflow template together with *task-conditioned principles* from execution feedback, i.e.
  which steps a task needs, judged from features visible before execution.
- **Stage II: adaptation learning.** Under different serving states, the teacher learns *capability
  knowledge* (which models can reliably handle which steps) and *adaptation guidelines* for adjusting
  workflow structure, effort, and model selection.
- **Online serving.** For each task, an LLM composer uses the task, the learned experience, user preferences,
  and the current serving state to construct a task-specific workflow (structure, per-step effort, and
  per-step model). A non-LLM executor runs it, while the serving platform adjusts resource allocation.

## Getting started

> Ready-to-use learned experience for all six applications is shipped in [`experience/`](experience/), so
> you can go straight to step 3.

```bash
# install
git clone https://github.com/Yufan-Du/SymbioSys-LLM-Serving.git && cd SymbioSys-LLM-Serving
pip install -e ".[test,api]"
bash symbiosys/aflow/setup.sh          # executor runtime (the scripts also run this if missing)

# 0. prepare a benchmark and launch the model pool
bash bench/hotpotqa/prepare.sh         # also: bcp, foqa, codepro, bcb, tp
scripts/serve.sh start                 # status | stop

# 1. Stage I: workflow learning for one application
export ANTHROPIC_API_KEY=...           # teacher LLM
scripts/learn_stage1.sh hotpotqa       # bcp | hotpotqa | foqa | humaneval_pro | bcb | tp

# 2. Stage II: adaptation learning (all applications)
scripts/measure_stage1.sh all          # idle per-step tier A/B of the Stage I states (shipped copies used if skipped)
scripts/learn_stage2.sh learn

# 3. online serving at a load level
scripts/run_online.sh medium --app hotpotqa    # light | medium | heavy | <arrivals.json>
```

Every script accepts `--help` and `--dry-run`.

**Requirements.** Python ≥ 3.10; a node with 8 GPUs for the small / medium / large model pool (we used
NVIDIA B200) and the model checkpoints listed in
[`serving/configs/`](serving/configs/); an Anthropic API key for the teacher (offline learning only). Some
benchmarks need a separate data download, which is described in [`bench/README.md`](bench/README.md).

## Repository layout

```
symbiosys/     the system
  stage1/        Stage I: workflow learning (teacher-guided search over templates and principles)
  stage2/        Stage II: adaptation learning (capability knowledge and adaptation guidelines)
  online/        online composer
  aflow/         workflow executor runtime
experience/    learned experience for the six applications (ready to serve)
serving/       model pool: vLLM replicas, gateway with live serving state, autoscaler, load generator
harness/       runs a request trace against the system and scores it
bench/         benchmark preparation, task-id splits and scorers
scripts/       entry points: serve, learn_stage1, measure_stage1, learn_stage2, run_online
tests/         unit tests
```

## Citation

If you find SymbioSys useful, please cite:

```bibtex
@article{du2026symbiosys,
  title   = {SymbioSys: Co-Adapting Agentic Workflows and LLM Serving Capacity},
  author  = {Du, Yufan and Du, Yuhang and Wang, Chengxuan and Wan, Zishen and Yu, Shan and
             Ren, Xuanfei and He, Zifan and Ding, Zijian and Tine, Blaise and Cong, Jason},
  journal = {arXiv preprint arXiv:2612.32668},
  year    = {2026}
}
```

## License

Apache 2.0. See [LICENSE](LICENSE).
