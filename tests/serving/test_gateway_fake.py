"""Runs the fake-vLLM gateway integration test (gateway_fake_stack.py) as a subprocess.
Slow (about two minutes) and opens local ports 8381-8393, so it only runs with SYMBIOSYS_SLOW_TESTS=1."""
import os, subprocess, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.skipif(os.environ.get("SYMBIOSYS_SLOW_TESTS") != "1", reason="set SYMBIOSYS_SLOW_TESTS=1 to run")
def test_gateway_against_fake_vllm():
    pytest.importorskip("aiohttp")
    r = subprocess.run([sys.executable, os.path.join(HERE, "gateway_fake_stack.py")], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
