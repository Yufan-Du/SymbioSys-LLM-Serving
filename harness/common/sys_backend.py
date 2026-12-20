"""Serving endpoint for the large-model pool (L): the production-stack router :PORT_FIXED_L (8602) in front of the think-off
shims. A caller default on the placeholder L address 127.0.0.1:8202 (AFlow model config) is rewritten to it; any other default is kept.
SYS_BACKEND must be "fixed" (the only backend in this repository). THINK_BUDGET: only "0" (thinking off) is served; it is recorded in
every output's meta."""
import os, sys
_E = os.environ.get
SETS = {"0": {"L": int(_E("PORT_FIXED_L", 8602))}}
LEGACY_L = "127.0.0.1:8202"


def think_budget():
    t = os.environ.get("THINK_BUDGET") or "0"
    if t not in SETS:
        raise SystemExit(f"THINK_BUDGET={t!r}: only '0' (thinking off) is served by this repository")
    return t


def fixed_url(default):
    if not default or LEGACY_L not in default:
        return default
    return default.replace(LEGACY_L, f"127.0.0.1:{SETS[think_budget()]['L']}")


def backend():
    b = os.environ.get("SYS_BACKEND") or "fixed"
    if b != "fixed":
        raise SystemExit(f"SYS_BACKEND={b!r}: only 'fixed' is supported")
    return b


def base_url(default):
    backend()
    return fixed_url(default)


def model_for(is_controller, default="L"):
    return default


if __name__ == "__main__":   # shell use: sys_backend.py url [default] -> base URL; think -> the thinking budget
    if sys.argv[1:2] == ["think"]: print(think_budget())
    else: print(base_url(sys.argv[2] if len(sys.argv) > 2 else ""))
