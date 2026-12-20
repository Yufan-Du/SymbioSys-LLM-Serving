#!/usr/bin/env python3
"""Check that locally prepared benchmark data holds the same items the paper evaluated (the repository carries no item text).

bench/item_text_sha1.json stores, per bench and per item id, the sha1 of the RAW public-dataset field(s) (utf-8, no normalisation):
  tp            validation[i].query                       (eval ids = index into the TravelPlanner VALIDATION set, 180 items)
                train[i].query                            (offline ids 't<i>' = index into the TravelPlanner TRAIN set, 45 items)
  foqa          question of the FanOutQA dev item with that id (fanout-final-dev.json)
  bcp           query of the BrowseComp-Plus item with that query_id (decrypted jsonl)
  hotpotqa      question of the item with that _id (AFlow's hotpotqa_test.jsonl / hotpotqa_validate.jsonl; some test _ids are integers)
                offline ids come from the HotpotQA TRAIN split: sha1 = null, ids only
  humaneval_pro raw_problem, new_problem  (CodeEval-Pro/humaneval-pro, HF split "train", id = integer)
  bcb           instruct_prompt, complete_prompt  (bigcode/bigcodebench v0.1.4, task_id "BigCodeBench/<n>")

usage: python3 bench/verify_items.py <bench|all> [--data DIR]     DIR default: $SYMBIOSYS_WORK/data (or ./work/data)
File locations under DIR (override with the env var in brackets):
  tp:            travelplanner/validation/travelplanner_validation_dataset.json, travelplanner/train/travelplanner_train_dataset.json [TP_VAL, TP_TRAIN]
  foqa:          fanoutqa/fanout-final-dev.json                                   [FOQA_DEV]
  bcp:           browsecomp_plus/browsecomp_plus_decrypted.jsonl                  [BCP_JSONL]
  hotpotqa:      hotpotqa/hotpotqa_test.jsonl, hotpotqa/hotpotqa_validate.jsonl    [HQ_TEST, HQ_VAL]
  humaneval_pro: codeeval_pro/humaneval_pro.json                                  [HEP_JSON]
  bcb:           bigcodebench/bcb.jsonl                                            [BCB_JSONL]
Exit 0 iff every stored sha1 of the bench(es) matches; prints matched / mismatched / missing / skipped(null) per split. Never prints item text."""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = json.load(open(os.path.join(HERE, "item_text_sha1.json")))
BENCHES = ["tp", "foqa", "bcp", "hotpotqa", "humaneval_pro", "bcb"]


def sha1(s): return hashlib.sha1(s.encode("utf-8")).hexdigest()


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def loader(bench, data):
    """returns fn(item_id, split) -> list[str] of raw field texts, or raises KeyError / FileNotFoundError"""
    P = lambda env, rel: os.environ.get(env) or os.path.join(data, rel)
    if bench == "tp":
        VAL = json.load(open(P("TP_VAL", "travelplanner/validation/travelplanner_validation_dataset.json"), encoding="utf-8"))
        TRp = P("TP_TRAIN", "travelplanner/train/travelplanner_train_dataset.json")
        TR = json.load(open(TRp, encoding="utf-8")) if os.path.exists(TRp) else None
        def f(i, split):
            if i.startswith("t"):
                if TR is None: raise FileNotFoundError(TRp)
                return [TR[int(i[1:])]["query"]]
            return [VAL[int(i)]["query"]]
        return f
    if bench == "foqa":
        D = {q["id"]: q for q in json.load(open(P("FOQA_DEV", "fanoutqa/fanout-final-dev.json"), encoding="utf-8"))}
        return lambda i, s: [D[i]["question"]]
    if bench == "bcp":
        D = {str(r["query_id"]): r for r in jl(P("BCP_JSONL", "browsecomp_plus/browsecomp_plus_decrypted.jsonl"))}
        return lambda i, s: [D[str(i)]["query"]]
    if bench == "hotpotqa":
        D = {}
        for rel, env in (("hotpotqa/hotpotqa_test.jsonl", "HQ_TEST"), ("hotpotqa/hotpotqa_validate.jsonl", "HQ_VAL")):
            p = P(env, rel)
            if os.path.exists(p):
                for r in jl(p): D[str(r["_id"])] = r
        if not D: raise FileNotFoundError(P("HQ_TEST", "hotpotqa/hotpotqa_test.jsonl"))
        return lambda i, s: [D[str(i)]["question"]]
    if bench == "humaneval_pro":
        D = {int(d["id"]): d for d in json.load(open(P("HEP_JSON", "codeeval_pro/humaneval_pro.json"), encoding="utf-8"))}
        return lambda i, s: [D[int(i)]["raw_problem"], D[int(i)]["new_problem"]]
    if bench == "bcb":
        D = {r["task_id"]: r for r in jl(P("BCB_JSONL", "bigcodebench/bcb.jsonl"))}
        def f(i, s):
            t = i if i.startswith("BigCodeBench/") else "BigCodeBench/" + i
            return [D[t]["instruct_prompt"], D[t].get("complete_prompt", "")]
        return f
    raise ValueError(bench)


def verify(bench, data):
    try:
        get = loader(bench, data)
    except FileNotFoundError as e:
        print(f"[{bench}] data file not found: {e}  (run bench/<app>/prepare.sh or set the env var, see --help)"); return False
    ok = True
    for split in ("eval", "offline"):
        items = TABLE[split].get(bench, {})
        m = mm = miss = skip = 0; bad = []
        for i, want in sorted(items.items()):
            if want is None: skip += 1; continue
            try: got = [sha1(t) for t in get(i, split)]
            except (KeyError, IndexError, FileNotFoundError): miss += 1; bad.append(("missing", i)); continue
            if got == want: m += 1
            else: mm += 1; bad.append(("mismatch", i))
        print(f"[{bench}] {split}: {len(items)} ids | matched {m} | mismatched {mm} | missing {miss} | skipped(null sha1) {skip}")
        for kind, i in bad[:20]: print(f"    {kind}: {i}")
        if mm or miss: ok = False
    return ok


if __name__ == "__main__":
    argv = sys.argv[1:]
    root = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(HERE)
    data = os.path.join(os.environ.get("SYMBIOSYS_WORK", os.path.join(root, "work")), "data")
    if "--data" in argv:
        k = argv.index("--data"); data = argv[k + 1]; argv = argv[:k] + argv[k + 2:]
    a = [x for x in argv if not x.startswith("--")]
    if not a or a[0] in ("-h", "--help"): print(__doc__); sys.exit(0)
    benches = BENCHES if a[0] == "all" else a
    rc = all([verify(b, data) for b in benches])
    print("VERIFY_ITEMS", "OK" if rc else "FAILED")
    sys.exit(0 if rc else 1)
