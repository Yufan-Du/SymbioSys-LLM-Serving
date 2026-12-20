"""CPU-only checks of the online runtime's pure helpers and of the shipped experience files."""
import hashlib, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "symbiosys", "online"))
APPS = ("bcp", "tp", "bcb", "foqa", "hotpotqa", "humaneval_pro")


def test_info_filter_strips_novel_content():
    import info_filter as IF
    kept, stripped, novel = IF.sanitize("Find the director first. The answer is Zorblax 1987.", "Who directed the film?")
    assert "Zorblax" not in kept and stripped and novel


def test_state_table_has_no_pool_names():
    import state_table as TV
    classmap = {"large": "L", "mid": "M", "small": "S"}
    refs = {"L": {"s_per_tok": 0.006}, "M": {"s_per_tok": 0.004}, "S": {"s_per_tok": 0.003}}
    rows = [{"pool": "L", "slowdown_x": 3.0, "in_flight": 40, "band": "offload more"},
            {"pool": "M", "slowdown_x": 1.0, "in_flight": 0, "band": "normal"},
            {"pool": "S", "slowdown_x": 1.1, "in_flight": 1, "band": "normal"}]
    crow = TV.class_rows(rows, classmap, refs)
    assert [r["class"] for r in crow][0].startswith("large")
    assert crow[0]["rel_price"] == 3.0
    text = TV.render(crow)
    assert "<price_table>" in text and "| L |" not in text


def test_guide_lint_clean():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "symbiosys/online/tools/lint_guide.py"),
                        os.path.join(ROOT, "experience/stage2/guide.md")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_experience_files_consistent():
    s2 = json.load(open(os.path.join(ROOT, "experience/stage2/stage2_state.json")))
    for app in APPS:
        p = os.path.join(ROOT, "experience", app, "stage1.json")
        st = json.load(open(p))
        assert {"template", "experience"} <= set(st)
        assert hashlib.md5(open(p, "rb").read()).hexdigest() == s2["stage1_states"][app]["md5"]
    spec = s2["artefacts"]["price_table_spec"]
    assert hashlib.md5(spec["text"].encode()).hexdigest() == spec["md5"]


def test_shipped_tier_ab_matches_capability_table():
    """the idle A/B column of the shipped capability table is exactly the shipped per-step tier A/B tables"""
    cap = json.load(open(os.path.join(ROOT, "experience/stage2/capability_table.json")))["ab"]
    ab = {}
    for b in APPS:
        j = json.load(open(os.path.join(ROOT, "experience", b, "tier_ab.json")))
        assert os.path.exists(os.path.join(ROOT, "experience", b, "tier_ab.md"))
        for c in j["cells"].values():
            if not str(c["step"]).startswith("FORM"):
                ab[f"{b}|{c['step']}|{c['tier']}"] = {"d_pass": c["d_pass"], "flips": c["flips"], "len": c.get("step_len_finish"), "base": j["baseline"]["pass"]}
    assert ab == cap
