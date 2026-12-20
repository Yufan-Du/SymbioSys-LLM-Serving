"""CPU-only checks of sys_backend.py URL rules and of the per-task entry point the replay calls."""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "harness", "common")


def run(env, code):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("SYS_", "THINK_BUDGET", "PORT_"))}; e.update(env)
    return subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {C!r}); import sys_backend as S; print({code})"],
                          env=e, capture_output=True, text=True, check=True).stdout.strip()


def test_fixed_rewrites_placeholder_l_address():
    assert run({}, "S.base_url('http://127.0.0.1:8202/v1')") == "http://127.0.0.1:8602/v1"
    assert run({}, "S.base_url('http://127.0.0.1:9999/v1')") == "http://127.0.0.1:9999/v1"
    assert run({"PORT_FIXED_L": "9602"}, "S.base_url('http://127.0.0.1:8202/v1')") == "http://127.0.0.1:9602/v1"
    assert run({}, "S.model_for(True)") == "L"


def test_online_entry_point_exists():
    p = os.path.join(ROOT, "symbiosys", "online", "run_one.sh")
    assert os.access(p, os.X_OK)
