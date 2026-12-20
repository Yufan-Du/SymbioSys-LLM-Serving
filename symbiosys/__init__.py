"""SymbioSys: co-adapting agentic workflows and LLM serving capacity.

The code is organised as scripts rather than an importable library:
  symbiosys/stage1/      offline Stage I learner (workflow + principles) and the per-task executor
  symbiosys/stage2/      offline Stage II learner (serving scenarios: capability knowledge + guidelines)
  symbiosys/online/      the deployed runtime (online LLM composer + non-LLM executor)
  symbiosys/aflow/       AFlow runtime setup (operators, templates, leak gate) used by the executor
  symbiosys/teacher_proxy.py  local proxy in front of the teacher model (Anthropic API)
"""
__version__ = "0.1.0"
