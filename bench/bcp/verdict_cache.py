"""BCP judge verdicts are computed once per output and persisted next to it:
  <out>.json.verdict  (JSON; not *.json, so no output glob picks it up)
  {qid, answer_sha256, judge_cfg_md5, pass, score, detail (judge_parsed, judge_raw), judged_at}
A cached verdict is reused only if the answer text hash and the judge request config (eval_case._req template) match;
otherwise the case is judged again and the file overwritten. Empty answers -> wrong without a judge call (as eval_case).
Usage: from verdict_cache import cached_eval; r = cached_eval(out_json_path, qid, answer_text)"""
import hashlib, inspect, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_case as E
JUDGE_CFG_MD5 = hashlib.md5((inspect.getsource(E._req) + E.JUDGE_URL).encode()).hexdigest()


def cached_eval(out_path, qid, text):
    p = out_path + ".verdict"
    h = hashlib.sha256((text or "").encode()).hexdigest()
    if os.path.exists(p):
        try:
            v = json.load(open(p))
            if v.get("answer_sha256") == h and v.get("judge_cfg_md5") == JUDGE_CFG_MD5 and str(v.get("qid")) == str(qid):
                return {"pass": v["pass"], "score": v["score"], "detail": v.get("detail"), "cached": True}
        except Exception:
            pass
    r = E.eval_case(qid, text)
    v = {"qid": str(qid), "answer_sha256": h, "judge_cfg_md5": JUDGE_CFG_MD5, "pass": r.get("pass"), "score": r.get("score"),
         "detail": r.get("detail"), "judged_at": time.time()}
    tmp = p + ".tmp"; json.dump(v, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, p)
    return dict(r, cached=False)
