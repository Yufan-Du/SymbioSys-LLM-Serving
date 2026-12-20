"""Model-pool tiers used by the Stage I executor and the online composer.

S/M/L are the small/medium/large model pools. Each tier is reached through a local chat shim with thinking
disabled (ports from serving/configs/ports.env). Capacity cost is priced in GPU-seconds per output token,
measured on the paper's serving stack."""
import os
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)

TIERS = ("S", "M", "L")
TIER_PRICE_PER_1K = {"S": 3.97, "M": 5.06, "L": 11.75}
TIER_PRICE_SOURCE = "GPU-s per output token measured on the serving stack (S .003968, M .005060, L .011754) x 1000"
TIER_PORTS_THINK0 = {"S": int(os.environ.get("PORT_SHIM_S", 8611)), "M": int(os.environ.get("PORT_SHIM_M", 8612)),
                     "L": int(os.environ.get("PORT_FIXED_L", 8602))}


def gpu_s(tier, out_tokens):
    return TIER_PRICE_PER_1K[tier] * (out_tokens or 0) / 1000.0


HQ_LOADER = "import sys,json,os; sys.path.insert(0, os.environ['SYMBIOSYS_ROOT'] + '/bench/hotpotqa')"
