#!/usr/bin/env python3
"""Memorisation check: overlap between every prompt of the frozen Stage I state and the offline
references (code apps: canonical solutions and hidden tests; TravelPlanner: gold plans; HotpotQA: gold answers and
supporting facts; BrowseComp-Plus and FanOutQA: gold answers and evidence titles).
  n-gram: shared word/punctuation 8-grams after lower-casing and whitespace normalisation;
  AST:    python code segments in a prompt -> AST subtrees shared with a reference solution.
usage: memcheck.py <app> [--sanitise]   (reads $SYMBIOSYS_RUNS and $SYMBIOSYS_FROZEN_DIR)"""
import ast, json, os, re, sys, glob, hashlib, subprocess
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)
V2 = f"{ROOT}/symbiosys/stage1"
BENCH = sys.argv[1]; SAN = "--sanitise" in sys.argv
RUNS = os.environ.get("SYMBIOSYS_RUNS", f"{WORK}/runs/stage1/{BENCH}"); FROZEN = os.environ.get("SYMBIOSYS_FROZEN_DIR", f"{WORK}/stage1_frozen")
ITEMS = open(f"{ROOT}/bench/splits/offline/{BENCH}.txt").read().split()
N = 8; MIN_NODES = 6
TOK = re.compile(r"\w+|[^\w\s]")


def toks(s):
    return TOK.findall(" ".join(str(s).lower().split()))


def ngrams(s, n=N):
    t = toks(s)
    return {" ".join(t[i:i + n]) for i in range(len(t) - n + 1)}


class Mask(ast.NodeTransformer):
    def visit_Name(self, n): return ast.copy_location(ast.Name(id="_", ctx=n.ctx), n)
    def visit_Constant(self, n): return ast.copy_location(ast.Constant(value="_"), n)
    def visit_arg(self, n): n.arg = "_"; return self.generic_visit(n)
    def visit_FunctionDef(self, n): n.name = "_"; return self.generic_visit(n)
    def visit_Attribute(self, n): n.attr = "_"; return self.generic_visit(n)


def subtrees(code, masked):
    out = set()
    try:
        tree = ast.parse(code)
    except Exception:
        return out
    if masked:
        tree = Mask().visit(tree); ast.fix_missing_locations(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.Load, ast.Store)): continue
        size = sum(1 for _ in ast.walk(node))
        if size >= MIN_NODES:
            out.add(ast.dump(node, annotate_fields=False))
    return out


def code_segments(text):
    """fenced blocks + maximal runs of consecutive lines that parse as python (>= 2 lines)"""
    segs = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    plain = re.sub(r"```(?:python)?\n.*?```", "\n", text, flags=re.S)
    lines = plain.split("\n"); i = 0
    while i < len(lines):
        best = None
        for j in range(min(len(lines), i + 40), i + 1, -1):
            chunk = "\n".join(l for l in lines[i:j])
            try:
                ast.parse(chunk)
                if sum(1 for l in lines[i:j] if l.strip()) >= 2 and re.search(r"\b(def|return|for|if|while|import|lambda)\b|[=\[\(]", chunk):
                    best = j; break
            except Exception:
                continue
        if best:
            segs.append("\n".join(lines[i:best])); i = best
        else:
            i += 1
    return [s for s in segs if s.strip()]


def refs():
    """-> list of (item, kind, text, is_code)"""
    out = []
    if BENCH == "humaneval_pro":
        data = {int(x["id"]): x for x in json.load(open(f"{ROOT}/bench/codepro/data/humaneval_pro.json"))}
        for i in ITEMS:
            x = data[int(i)]
            for k in ("new_solution", "raw_solution", "test", "new_test", "raw_test", "test_code", "tests"):
                if x.get(k): out.append((i, k, str(x[k]), True))
    elif BENCH == "bcb":
        for l in open(f"{ROOT}/bench/bcb/data/bcb.jsonl"):
            x = json.loads(l)
            if x["task_id"] in ITEMS:
                for k in ("canonical_solution", "test"):
                    if x.get(k): out.append((x["task_id"], k, str(x[k]), True))
    elif BENCH == "tp":
        ds = json.load(open(f"{WORK}/data/travelplanner/train/travelplanner_train_dataset.json"))
        for i in ITEMS:
            out.append((i, "annotated_plan", str(ds[int(i[1:])]["annotated_plan"]), False))
    elif BENCH == "hotpotqa":
        for l in open(f"{ROOT}/bench/hotpotqa/data/hotpotqa_train_offline.jsonl"):
            x = json.loads(l)
            if x["_id"] in ITEMS:
                out.append((x["_id"], "answer", x["answer"], False))
                sf = {t for t, _ in x.get("supporting_facts", [])}
                for title, sents in x["context"]:
                    if title in sf: out.append((x["_id"], "supporting:" + title, title + " " + " ".join(sents), False))
    elif BENCH == "bcp":
        g = json.loads(subprocess.run(["python3", "-c", "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/bcp'); from get_task import gt; G=gt(); print(json.dumps({k: G[k] for k in sys.argv[1:]}, default=str))", *ITEMS], capture_output=True, text=True).stdout)
        for i in ITEMS:
            x = g[i]
            for k, v in x.items():
                if k in ("query", "problem", "question"): continue
                if isinstance(v, str) and v.strip(): out.append((i, k, v, False))
                elif isinstance(v, list): out.append((i, k, " ".join(map(str, v)), False))
    elif BENCH == "foqa":
        d = json.loads(subprocess.run([f"{WORK}/venvs/fanoutqa/bin/python", "-c", "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/foqa'); from foqa_common import DEV; print(json.dumps({k: DEV[k] for k in sys.argv[1:]}, default=str))", *ITEMS], capture_output=True, text=True, cwd=f"{ROOT}/bench/foqa").stdout)
        for i in ITEMS:
            x = d[i]
            out.append((i, "answer", json.dumps(x.get("answer"), ensure_ascii=False), False))
            ev = x.get("necessary_evidence") or []
            for e in ev:
                if isinstance(e, dict): out.append((i, "evidence_title", str(e.get("title", "")), False))
            for q in x.get("decomposition", []) or []:
                if isinstance(q, dict) and q.get("answer") is not None: out.append((i, "sub_answer", json.dumps(q["answer"], ensure_ascii=False), False))
    return out


def symbiosys_prompts():
    f = f"{FROZEN}/{BENCH}/state.json"
    if not os.path.exists(f): return {}
    st = json.load(open(f)); T = st["template"]; out = {}
    for k, v in T.items():
        if isinstance(v, dict) and v.get("prompt", "").strip(): out[f"ours:{k}.prompt"] = v["prompt"]
    out["ours:flow_notes"] = T.get("flow_notes", "")
    out["ours:experience"] = st.get("experience_tagged") or st.get("experience", "")
    return out


def check(prompts, R):
    res = {}
    ref_ng = {}
    for item, kind, text, is_code in R:
        ref_ng[(item, kind)] = ngrams(text)
    ref_ast = {}
    for item, kind, text, is_code in R:
        if is_code:
            ref_ast[(item, kind)] = (subtrees(text, False), subtrees(text, True))
    for name, p in prompts.items():
        png = ngrams(p); hits = []
        for key, ng in ref_ng.items():
            common = png & ng
            if common:
                hits.append({"item": key[0], "ref": key[1], "n_shared_8grams": len(common), "examples": sorted(common, key=len, reverse=True)[:3]})
        ast_hits = []
        segs = code_segments(p)
        if segs and ref_ast:
            p_exact = set().union(*[subtrees(s, False) for s in segs]); p_mask = set().union(*[subtrees(s, True) for s in segs])
            for key, (ex, ma) in ref_ast.items():
                ce, cm = p_exact & ex, p_mask & ma
                if ce or cm:
                    big = max((d.count("(") for d in (ce or cm)), default=0)
                    ast_hits.append({"item": key[0], "ref": key[1], "exact_subtrees": len(ce), "masked_subtrees": len(cm), "largest_nodes_approx": big})
        res[name] = {"chars": len(p), "code_segments": len(segs), "ngram_hits": sorted(hits, key=lambda h: -h["n_shared_8grams"]), "ast_hits": sorted(ast_hits, key=lambda h: -(h["exact_subtrees"] * 10 + h["masked_subtrees"]))}
    return res


def sanitise_state(res):
    """remove prompt lines containing an n-gram hit or belonging to a code segment with an exact AST hit; write frozen state (keep unsanitised)"""
    f = f"{FROZEN}/{BENCH}/state.json"; st = json.load(open(f)); T = st["template"]; changed = []
    for name, r in res.items():
        if not name.startswith("ours:") or (not r["ngram_hits"] and not any(h["exact_subtrees"] for h in r["ast_hits"])): continue
        key = name.split(":", 1)[1]
        text = T[key.split(".")[0]]["prompt"] if key.endswith(".prompt") else (T["flow_notes"] if key == "flow_notes" else st.get("experience_tagged", ""))
        bad_ng = {g for h in r["ngram_hits"] for g in h["examples"]} | set()
        for h in r["ngram_hits"]:
            pass
        lines = text.split("\n"); keep = []
        allng = set()
        for item, kind, rt, is_code in refs():
            allng |= ngrams(rt)
        for ln in lines:
            if ngrams(ln) & allng or (r["ast_hits"] and any(h["exact_subtrees"] for h in r["ast_hits"]) and re.search(r"^\s*(def |return |for |if |while |\w+\s*=)", ln)):
                changed.append((name, ln[:120])); continue
            keep.append(ln)
        new = "\n".join(keep)
        if key.endswith(".prompt"): T[key.split(".")[0]]["prompt"] = new
        elif key == "flow_notes": T["flow_notes"] = new
        else:
            st["experience_tagged"] = new; st["experience"] = re.sub(r"\s*\[support:[^\]]*\]", "", new); st["experience_for_composer"] = st["experience"]
    if changed:
        if not os.path.exists(f"{FROZEN}/{BENCH}/state_unsanitised.json"):
            os.rename(f, f"{FROZEN}/{BENCH}/state_unsanitised.json")
        st["sanitised_by_memcheck"] = [c for c in changed]
        json.dump(st, open(f, "w"), indent=1)
    return changed


if __name__ == "__main__":
    R = refs()
    prompts = symbiosys_prompts()
    res = check(prompts, R)
    os.makedirs(RUNS, exist_ok=True)
    json.dump({"bench": BENCH, "n_refs": len(R), "ref_kinds": sorted({k for _, k, _, _ in R})[:12], "results": res}, open(f"{RUNS}/memcheck.json", "w"), indent=1)
    L = [f"## Memorisation check {BENCH} (8-gram + AST-subtree overlap of every frozen prompt with the {len(R)} D_off reference texts: {sorted({k.split(':')[0] for _, k, _, _ in R})})\n",
         "| prompt | chars | code segs | items with shared 8-grams (max shared) | items with shared AST subtrees (exact / masked) |", "|---|---|---|---|---|"]
    for name, r in res.items():
        ng = r["ngram_hits"]; ah = r["ast_hits"]
        L.append(f"| {name} | {r['chars']} | {r['code_segments']} | {len({h['item'] for h in ng})} ({max([h['n_shared_8grams'] for h in ng], default=0)}) | "
                 f"{len({h['item'] for h in ah if h['exact_subtrees']})} / {len({h['item'] for h in ah if h['masked_subtrees']})} |")
    for name, r in res.items():
        for h in r["ngram_hits"][:5]:
            L.append(f"- {name} ~ item {h['item']} [{h['ref']}]: {h['n_shared_8grams']} shared 8-grams, e.g. \"{h['examples'][0]}\"")
        for h in r["ast_hits"][:5]:
            if h["exact_subtrees"]: L.append(f"- {name} ~ item {h['item']} [{h['ref']}]: {h['exact_subtrees']} exact AST subtrees ({h['masked_subtrees']} masked)")
    if SAN:
        ch = sanitise_state(res)
        L.append(f"\nSanitised ours frozen state: {len(ch)} lines removed" + ("" if not ch else "; unsanitised copy kept as state_unsanitised.json"))
        for n, l in ch[:20]: L.append(f"  - {n}: {l}")
    open(f"{RUNS}/memcheck.md", "w").write("\n".join(L)); print("\n".join(L))
