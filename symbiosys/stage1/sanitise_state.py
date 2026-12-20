#!/usr/bin/env python3
"""Sanitise a frozen Stage I state after a memorisation-check hit: remove code-like lines and item-specific solution
skeletons from every prompt, and every principle that refers to them. Deterministic; the unsanitised state is kept as
state_unsanitised.json and the removed text is recorded in the state's "sanitised" field.
usage: sanitise_state.py <frozen_state_dir>"""
import json, os, re, sys, hashlib
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)
H = os.path.expanduser("~"); V2 = f"{ROOT}/symbiosys/stage1"
CODE_LINE = re.compile(r"^(\s{4,}\S|\s*(return|for |while |if |elif |else:|def |import |from )\b|\s*\w+(\s*,\s*\w+)*\s*=[^=])")
CODE_TOKEN = re.compile(r"\b\w+\([^()]*\)|\b\w+\[[^\]]*\]|\s=\s|[a-z_]\w*\s*[\*\+\-/]\s*[a-z_(]|<[a-z][^<>]{3,}>|\b(rebind|skeleton|bisect\w*)\b")

def clean(text, name, removed):
    out = []
    for para in re.split(r"\n\s*\n", text):
        lines = para.split("\n"); codey = [l for l in lines if CODE_LINE.match(l) and l.strip()]; nonblank = [l for l in lines if l.strip()]
        if "Trigger:" in para or (len(codey) >= 2 and len(codey) >= 0.5 * len(nonblank)):
            removed.append((name, "paragraph", para[:300])); continue
        if re.match(r"\s*\(?\d+\)?[.)]?\s+(?:[A-Za-z][\w'-]*\s?){1,3}:", lines[0]) and not re.search(r"```|code block", lines[0]):
            removed.append((name, "topic-item paragraph", para[:300])); continue
        kept = []
        for l in lines:
            if l.strip() and CODE_LINE.match(l) and (l.startswith("    ") or "=" in l or l.strip().startswith("return")):
                removed.append((name, "line", l[:200])); continue
            if CODE_TOKEN.search(l) and not re.search(r"```|code block", l):
                removed.append((name, "code-token line", l[:200])); continue
            if re.match(r"\s*\(?\d+\)?[.)]?\s+(?:[A-Za-z][\w'-]*\s?){1,3}:", l) and not re.search(r"```|code block", l):
                removed.append((name, "topic-item line", l[:200])); continue
            if re.match(r"\s{2,}\S", l) or re.search(r"\b(never|only) (call|keep|track|slice)\b.*\b(helper|offsets?|positions?|original input)\b", l, re.I):
                removed.append((name, "indented/recipe-remnant line", l[:200])); continue
            kept.append(l)
        if "\n".join(kept).strip(): out.append("\n".join(kept))
    return "\n\n".join(out)


def main(B):
    D = f"{os.environ.get('SYMBIOSYS_FROZEN_DIR', WORK + '/stage1_frozen')}/{B}"
    src = f"{D}/state_unsanitised.json" if os.path.exists(f"{D}/state_unsanitised.json") else f"{D}/state.json"
    st = json.load(open(src)); removed = []
    T = st["template"]
    for k, v in T.items():
        if isinstance(v, dict) and v.get("prompt", "").strip(): v["prompt"] = clean(v["prompt"], f"{k}.prompt", removed)
    T["flow_notes"] = clean(T.get("flow_notes", ""), "flow_notes", removed)
    rules = []
    for ln in (st.get("experience_tagged") or "").splitlines():
        if re.search(r"STEP 0|pattern[s]? [A-D]\b|skeleton|canonical|rebind|set union|returned as a set", ln, re.I) or CODE_TOKEN.search(ln): removed.append(("experience", "rule", ln[:200])); continue
        rules.append(ln)
    st["experience_tagged"] = "\n".join(rules)
    st["experience"] = re.sub(r"\s*\[support:[^\]]*\]", "", st["experience_tagged"]); st["experience_for_composer"] = st["experience"]
    if not os.path.exists(f"{D}/state_unsanitised.json"): os.rename(f"{D}/state.json", f"{D}/state_unsanitised.json")
    st["sanitised"] = {"by": "sanitise_state.py", "n_removed": len(removed), "source_md5": hashlib.md5(open(f"{D}/state_unsanitised.json", "rb").read()).hexdigest()}
    json.dump(st, open(f"{D}/state.json", "w"), indent=1); json.dump(removed, open(f"{D}/sanitised.json", "w"), indent=1)
    fz = json.load(open(f"{D}/FROZEN.json")); fz["sanitised"] = True; fz["state_md5"] = hashlib.md5(open(f"{D}/state.json", "rb").read()).hexdigest(); json.dump(fz, open(f"{D}/FROZEN.json", "w"), indent=1)
    print(f"{B}: removed {len(removed)} fragments; prompt chars now", {k: len(v.get("prompt", "")) for k, v in T.items() if isinstance(v, dict) and "prompt" in v}, "rules", len(rules))
    for r in removed: print("  -", r[0], r[1], r[2][:110].replace("\n", " | "))


if __name__ == "__main__":
    main(sys.argv[1])
