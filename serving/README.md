# serving/: the LLM serving stack (paper Appendix B)

SymbioSys runs on a model pool {S, M, L}, one elastic gateway per pool with an HPA-style autoscaler, and
chat shims that turn thinking off.

Paper hardware: one node with 8x B200, vLLM 0.31.0, CUDA 13.0, PyTorch 2.13. All services listen on 127.0.0.1. Default ports are in
`configs/ports.env`; `configs/example.yaml` describes the same deployment with placeholders for checkpoints and GPUs.

## Components

| dir | what | ports (default) |
|---|---|---|
| `vllm/` | vLLM launch scripts: S = Qwen3.6-35B-A3B (GPU0), M = Qwen3.8-27B-FP8 + MTP (GPU1), L = Qwen3.8-Flash-Next-FP8 TP2 + MTP (GPU4-5, docker), judge = Qwen3-32B (GPU2; BrowseComp-Plus judge and TravelPlanner plan parser), BrowseComp-Plus retrieval service (`search_service.py`, GPU2) | S 8101, M 8102, L 8103, judge 8105, search 8091 |
| `gateway/` | `gateway.py`: per-pool gateway (least-outstanding routing over awake replicas, `/metrics?view=next` telemetry, `/status`, `/admin/*`) and the autoscaler that wakes and sleeps one elastic replica per pool (vLLM sleep mode, GPU6-7). `elastic.sh` starts the elastic replicas (pre-paying the first sleep) and the gateway. Config: `configs/gateway.json` | gateways 8321-8323, control 8370, elastic 8361-8363 |
| `shims/` | `chat_shim.py`: OpenAI chat shim with thinking disabled (budget 0) in front of each gateway; `start_fixed_router.sh`: production-stack vllm-router over the shims (the "Fixed (L)" path, model name `L`); official BrowseComp-Plus MCP servers | shims 8611-8614, Fixed-L 8602, MCP 8203/8204 |
| `load/` | `background_loadgen.py`: synthetic background load on one pool (hold / calib); `bg_ctl.sh`: background controller used by the Stage II learner; `calibrate_background.sh`: finds the concurrency that gives a target gateway slowdown (result format: `configs/calibration_example.json`) | - |

## Bring-up order

```bash
export SYMBIOSYS_WORK=/path/to/work          # venvs/, upstream/, models/ (or SYMBIOSYS_MODELS), logs/, runs/
export L_IMAGE=<docker image with vLLM 0.31.0 that serves Qwen3.8-Flash-Next>
serving/start_all.sh start      # S, M, search, L, judge, MCP -> elastic replicas (asleep) + gateway -> shims -> Fixed (L) router
serving/start_all.sh status
serving/start_all.sh stop
```

Expected environments under `$SYMBIOSYS_WORK/venvs/`: `vllm` (vLLM 0.31.0 for S, M, judge and elastic S/M), `prodstack` (aiohttp and
vllm-router for the gateway, shims and Fixed-L router).
Upstream checkouts go under `$SYMBIOSYS_WORK/upstream/` (BrowseComp-Plus with its faiss indexes).

`gateway.json` holds `idle_s_per_tok`, the idle per-token latency of each pool measured on the paper hardware. The autoscaler's slowdown
signal is relative to it, so re-measure it on other hardware (`load/background_loadgen.py calib` prints the idle probe). Re-calibrate
the background concurrencies the same way.
