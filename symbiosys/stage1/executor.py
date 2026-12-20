#!/usr/bin/env python3
"""SymbioSys Stage I executor: run one task with a learned workflow state.

State file SYMBIOSYS_STATE (JSON: {"template": ..., "experience": ...}).
(1) composer: one model call that reads the task, the rendered workflow template and the learned principles and returns a
    per-task plan over the application's fixed step menu (menu.py);
(2) the non-LLM executor runs the chosen steps with AFlow's operators (the installed operator files of the application's
    AFlow workspace) and the template's step prompts.
With SYMBIOSYS_PER_STEP_TIERS=1 each step is sent to its model pool (S/M/L) through the thinking-disabled shims
(step_tiers.TIER_PORTS_THINK0); otherwise every call goes to the large pool.
Output: one JSON record per task (answer, every model call with tokens/latency/tier, plan, telemetry).
usage: executor.py <app> <task_id> <out_json>   (normally invoked through run_case.sh)"""
import asyncio, hashlib, importlib, json, os, re, sys, time, traceback, urllib.request
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK") or os.path.join(ROOT, "work")
os.environ.setdefault("SYMBIOSYS_ROOT", ROOT); os.environ.setdefault("SYMBIOSYS_WORK", WORK)
HOME = os.path.expanduser("~")
AH = f"{ROOT}/symbiosys/aflow"; AFLOW_WS = os.environ.get("SYMBIOSYS_AFLOW_WS") or f"{WORK}/aflow/installed_ws"
V2 = f"{ROOT}/symbiosys/stage1"
AFLOW_DIR = os.environ.get("SYMBIOSYS_AFLOW_DIR") or f"{WORK}/upstream/AFlowPro"
os.chdir(AFLOW_DIR); sys.path.insert(0, AFLOW_DIR)
sys.path.append(AFLOW_WS); sys.path.append(AH); sys.path.append(V2)
from scripts.async_llm import LLMsConfig, create_llm_instance
import scripts.async_llm as AL
import menu as M
import step_tiers as TI
import contextvars
CUR_STEP = contextvars.ContextVar("cur_step", default=None)
CUR_MAXTOK = contextvars.ContextVar("cur_maxtok", default=None)
CALL_META = []


def wrap_llm(llm, tier):
    """Per-call max_tokens override (from the step's template cap) and tier/step/output-token tagging; no shared code is modified"""
    orig = llm.aclient.chat.completions.create

    async def create(*a, **kw):
        cap = CUR_MAXTOK.get()
        if cap and "max_tokens" in kw:
            kw["max_tokens"] = max(256, min(int(kw["max_tokens"]), int(cap)))
        resp = await orig(*a, **kw)
        try:
            CALL_META.append({"tier": tier, "step": CUR_STEP.get(), "out": resp.usage.completion_tokens, "max_tokens": kw.get("max_tokens"),
                              "served": getattr(resp, "model", None)})
        except Exception:
            CALL_META.append({"tier": tier, "step": CUR_STEP.get()})
        return resp
    llm.aclient.chat.completions.create = create
    return llm


async def tagged(step, T, coro_factory):
    """run one step's LLM call(s) in their own context (step name + max_tokens cap), so concurrent steps of different tiers do not mix"""
    CUR_STEP.set(step); CUR_MAXTOK.set(M.step_max_tokens(T, step) if M.is_tiered(T) else None)
    return await coro_factory()


def make_llm_factory(llm_cfg, T, backend, create_llm_instance):
    """-> (LF, info). LF(step, plan) returns the LLM client for the step's tier: one client for everything for an untiered
    template; otherwise the per-tier think0 shims (S :8611, M :8612) and the L router :8602 (fixed backend)."""
    if not M.is_tiered(T):
        llm = create_llm_instance(llm_cfg)
        return (lambda step, plan=None: llm), {"tiered": False}
    import copy
    assert backend == "fixed", f"unknown backend {backend!r}"
    assert os.environ.get("THINK_BUDGET") == "0", "fixed tiers need the think0 serving set (THINK_BUDGET=0)"
    llms = {}
    for tier, port in TI.TIER_PORTS_THINK0.items():
        c = copy.deepcopy(llm_cfg); c.base_url = f"http://127.0.0.1:{port}/v1"; c.model = tier
        llms[tier] = wrap_llm(create_llm_instance(c), tier)

    override = os.environ.get("SYMBIOSYS_TIER_OVERRIDE", "").strip().upper()[:1] or None
    if override and override not in TI.TIERS:
        raise SystemExit(f"SYMBIOSYS_TIER_OVERRIDE={override!r} not in S/M/L")

    step_over = {}
    for kv in os.environ.get("SYMBIOSYS_STEP_TIERS", "").split(","):
        if ":" in kv:
            s_, t_ = kv.split(":", 1); step_over[s_.strip()] = t_.strip().upper()[:1]

    def LF(step, plan=None):
        tier = override or step_over.get(step) or (plan or {}).get(f"{step}_tier") or M.step_tier(T, step)
        return llms.get(tier, llms["L"])
    return LF, {"tiered": True, "backend": "fixed", "ports": TI.TIER_PORTS_THINK0, "tier_override": override, **({"step_tier_override": step_over} if step_over else {})}

DSN = {"tp": "NBTravelPlanner", "humaneval_pro": "T0HEPro", "bcb": "T0BCB", "hotpotqa": "T0HotpotQA", "bcp": "NBBCP", "foqa": "NBFanOutQA"}

COMPOSER_PROMPT = """You are the flow composer of an agent for {kind}. For the task below, decide which steps of the flow to run and with
which parameters. Cost matters: every LLM call costs tokens and time, and the number of steps should be SUFFICIENT for this task, not
maximal. Quality matters more: do not drop a step the task needs. Steps marked NOT AVAILABLE must stay off.

{template}

Observable facts about this task: {features}

TASK:
{task}

Output ONLY a JSON object, no other text:
{schema}"""


def parse_json_obj(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        try:
            return json.loads(m.group(0).replace("True", "true").replace("False", "false"))
        except Exception:
            return None


def has_code(s):
    return bool(s and re.search(r"\bdef\s+\w+\s*\(", s))


async def run_code(bench, problem, entry_point, n_tests, T, exp, op, LF, traj):
    feats = M.task_features(bench, problem, n_tests)
    plan = await compose(bench, problem, T, exp, feats, LF, traj)
    custom = lambda step: op.Custom(LF(step, plan)); ccg = op.CustomCodeGenerate(LF("generate", plan)); sce = op.ScEnsemble(LF("ensemble", plan)); test = op.Test(LF("test", plan))
    gen_input = problem
    if plan["plan"]:
        pl = await tagged("plan", T, lambda: custom("plan")(input=f"\nProblem:\n{problem}\n\nTarget function name: {entry_point}\n", instruction=T["plan"]["prompt"]))
        if pl.get('response') and pl['response'].strip():
            gen_input = problem + f"\n\nImplementation plan for the target function (follow it):\n{pl['response']}\n"
    gprompt = T["generate"]["prompt"]
    t0 = time.time()
    cands = await asyncio.gather(*[tagged("generate", T, lambda: ccg(problem=gen_input, entry_point=entry_point, instruction=gprompt)) for _ in range(plan["n_samples"])])
    traj["fanout_width"] = plan["n_samples"]; traj["fanout_wall_s"] = round(time.time() - t0, 2)
    cands = [c.get('response', '') if c else '' for c in cands]
    cands = [c for c in cands if c and c.strip()] or ['']
    distinct = len(set(c.strip() for c in cands)); traj["n_distinct_candidates"] = distinct
    if len(cands) > 1 and distinct > 1:
        ens = await tagged("ensemble", T, lambda: sce(solutions=cands, problem=problem))
        sol = ens['response'] if ens and ens.get('response') and ens['response'].strip() else cands[0]
        traj["ensemble_called"] = True
    else:
        sol = cands[0]; traj["ensemble_called"] = False
    final = sol
    if plan["review"]:
        rv = await tagged("review", T, lambda: custom("review")(input=f"\nProblem:\n{problem}\n\nTarget function name: {entry_point}\n\nDraft solution:\n{sol}\n", instruction=T["review"]["prompt"]))
        r = rv.get('response') or ''
        if has_code(r):
            final = r
        traj["review_changed"] = final.strip() != sol.strip()

    def pub(s):
        try:
            return test.exec_code(s, entry_point) == "no error"
        except Exception:
            return False
    if n_tests:
        traj["public_pass_before_test"] = pub(final)
    if plan["test_loops"] > 0 and n_tests:
        try:
            t = await tagged("test", T, lambda: test(problem=problem, solution=final, entry_point=entry_point, test_loop=plan["test_loops"]))
            final = t.get('solution') if t and t.get('solution') and str(t.get('solution')).strip() else final
            traj["public_pass_after_test"] = bool(t.get("result"))
        except Exception as e:
            traj["test_error"] = str(e)[:200]
        if plan["fail_resample"] and not pub(final):
            c = await tagged("fail_resample", T, lambda: ccg(problem=problem, entry_point=entry_point, instruction=gprompt))
            alt = c.get('response', '') if c else ''
            traj["resample_used"] = bool(alt and pub(alt))
            if traj["resample_used"]:
                final = alt
    elif plan["test_loops"] > 0:
        traj["test_skipped_no_public_tests"] = True
    return final or sol or ""


def tp_final_from_review(txt, draft):
    t = str(txt or "")
    if "FINAL PLAN:" in t:
        t = t.split("FINAL PLAN:")[-1]
    if "Day 1:" in t:
        t = t[t.find("Day 1:"):].strip()
    return t if t.strip() and "Day 1" in t else (draft if draft.strip() else t)


async def run_tp(bench, problem, T, exp, op, LF, traj):
    feats = M.task_features(bench, problem)
    plan = await compose(bench, problem, T, exp, feats, LF, traj)
    custom = lambda step: op.Custom(LF(step, plan)); sce = op.ScEnsemble(LF("ensemble", plan))
    try:
        tools = op.TravelTools(LF("gather", plan))
    except TypeError:
        tools = op.TravelTools()
    info = ""; nact = []
    for _ in range(plan["gather_rounds"]):
        acts = await tagged("gather", T, lambda: custom("gather")(input=problem + "\n\nInformation gathered so far:\n" + (info if info else "(none yet)") + "\n\nNow output the next tool actions:", instruction=T["gather"]["prompt"]))
        res = await tools(actions=acts.get('response', ''))
        r = str(res.get('response', '')); nact.append(r.count(":\n")); info += ("\n" if info else "") + r
    traj["tool_actions_per_round"] = nact
    digest = ""
    if plan["digest"]:
        digest = (await tagged("digest", T, lambda: custom("digest")(input="Travel request:\n" + problem + "\n\nReference information returned by the travel tools:\n" + (info or "(none)") + "\n", instruction=T["digest"]["prompt"]))).get('response', '') or ""
    if not info and not digest:
        pin = problem
    else:
        pin = "Travel request:\n" + problem + ("\n\nConstraint summary / pre-filtered candidates:\n" + digest if digest else "") + ("\n\nReference information returned by the travel tools (the only allowed information source):\n" + info if info else "") + "\n\nNow write the plan:"
    t0 = time.time()
    drafts = await asyncio.gather(*[tagged("plan", T, lambda: custom("plan")(input=pin, instruction=T["plan"]["prompt"])) for _ in range(plan["n_samples"])])
    traj["fanout_width"] = plan["n_samples"]; traj["fanout_wall_s"] = round(time.time() - t0, 2)
    drafts = [d.get('response', '') if d else '' for d in drafts]
    drafts = [d for d in drafts if d and d.strip()] or ['']
    distinct = len(set(d.strip() for d in drafts)); traj["n_distinct_candidates"] = distinct
    if len(drafts) > 1 and distinct > 1:
        ens = await tagged("ensemble", T, lambda: sce(solutions=drafts))
        draft = ens['response'] if ens and ens.get('response') and ens['response'].strip() else drafts[0]
        traj["ensemble_called"] = True
    else:
        draft = drafts[0]; traj["ensemble_called"] = False
    if plan["extra_actions"]:
        ea = await tagged("extra_actions", T, lambda: custom("extra_actions")(input="Travel request:\n" + problem + "\n\nDraft plan:\n" + draft + "\n", instruction=T["extra_actions"]["prompt"]))
        res = await tools(actions=ea.get('response', ''))
        r = str(res.get('response', '')); traj["extra_actions_n"] = r.count(":\n")
        info += ("\n\nAdditional tool results:\n" if info else "") + r
    final = draft
    if plan["review"]:
        rv = await tagged("review", T, lambda: custom("review")(input="Travel request:\n" + problem + ("\n\nConstraint summary / pre-filtered candidates:\n" + digest if digest else "") + "\n\nReference information returned by the travel tools (the only allowed information source):\n" + (info or "(none)") + "\n\nDraft plan:\n" + draft + "\n\nNow audit the draft and output the final plan:", instruction=T["review"]["prompt"]))
        final = tp_final_from_review(rv.get('response', ''), draft)
        traj["review_changed"] = final.strip() != draft.strip()
    return final or ""


def parse_queries(txt, used, k=4):
    out = []
    for l in str(txt or "").split("\n"):
        q = l.strip().strip('-*"\'` ').strip()
        q = re.sub(r"^\d+[\.\)]\s*", "", q).strip()
        if q and q not in used and q not in out and len(q) > 2:
            out.append(q)
    return out[:k]


async def run_qa(bench, problem, T, exp, op, LF, traj):
    feats = M.task_features(bench, problem)
    plan = await compose(bench, problem, T, exp, feats, LF, traj)
    custom = lambda step: op.Custom(LF(step, plan)); sce = op.ScEnsemble(LF("ensemble", plan)); ag = op.AnswerGenerate(LF("recall", plan))
    tool = M.QA_TOOLS[bench]; tl = LF("gather", plan)
    search = op.BCPSearch(tl) if tool == "bcp" else (op.WikiSearch(tl) if tool == "wiki" else None)
    getdoc = op.BCPGetDocument(tl) if tool == "bcp" else None
    info = ""; used = []; nq = []
    for _ in range(plan.get("gather_rounds", 0) if search else 0):
        q = await tagged("gather", T, lambda: custom("gather")(input=problem + "\n\nInformation gathered so far:\n" + (info if info else "(none yet)") + "\n\nNow output the next search queries, one per line:", instruction=T["gather"]["prompt"]))
        qs = parse_queries(q.get("response", ""), used, plan.get("max_queries", 4))
        if not qs:
            nq.append(0); continue
        used += qs
        t0 = time.time()
        res = await asyncio.gather(*[search(query=x) for x in qs], return_exceptions=True)
        traj["search_fanout_max"] = max(traj.get("search_fanout_max", 0), len(qs)); traj.setdefault("search_wall_s", 0.0); traj["search_wall_s"] += round(time.time() - t0, 2)
        nq.append(len(qs))
        info += ("\n\n" if info else "") + "\n\n".join(f"[search: {x}]\n" + str(r.get("response", ""))[:6000] for x, r in zip(qs, res) if isinstance(r, dict))
    traj["queries_per_round"] = nq
    if getdoc and plan.get("read_docs", 0) and info:
        import collections
        ids = [d for d, _ in collections.Counter(re.findall(r'"docid"\s*:\s*"?([^",}\s]+)', info)).most_common(plan["read_docs"])]
        docs = await asyncio.gather(*[getdoc(docid=d) for d in ids], return_exceptions=True)
        traj["docs_read"] = len(ids)
        info += "\n\nFULL TEXT OF TOP DOCUMENTS:\n" + "\n\n".join(str(r.get("response", ""))[:5000] for r in docs if isinstance(r, dict))
    ctx = ("\n\nGathered information (search results; the reference to ground the answer in):\n" + info) if info else ""
    if plan.get("digest") and info and str((T.get("digest") or {}).get("prompt", "")).strip():
        dg = await tagged("digest", T, lambda: custom("digest")(input=problem + ctx + "\n\nNow write the digest:", instruction=T["digest"]["prompt"]))
        dtxt = (dg.get("response") or "") if isinstance(dg, dict) else ""
        if isinstance(dtxt, str) and dtxt.strip():
            ctx = "\n\nDigest of the gathered information (condensed once; ground the answer in it):\n" + dtxt.strip(); traj["digest_used"] = True
    pre = ""
    if plan["decompose"]:
        d = await tagged("decompose", T, lambda: custom("decompose")(input=problem + ctx + "\n", instruction=T["decompose"]["prompt"]))
        pre = d.get("response", "") or ""
    if not info and not pre:
        ain = problem
    else:
        ain = problem + ("\n\nDecomposition / reasoning sketch:\n" + pre if pre else "") + ctx + "\n\nNow answer the question:"
    t0 = time.time()
    jobs = [tagged("answer", T, lambda: custom("answer")(input=ain, instruction=T["answer"]["prompt"])) for _ in range(plan["n_samples"])]
    if plan["recall"]:
        jobs.append(tagged("recall", T, lambda: ag(input=problem + ctx)))
    outs = await asyncio.gather(*jobs, return_exceptions=True)
    traj["fanout_width"] = len(jobs); traj["fanout_wall_s"] = round(time.time() - t0, 2)
    cands = []
    for r in outs:
        if isinstance(r, dict):
            v = (r.get("response") or r.get("answer") or "")
            if isinstance(v, str) and v.strip(): cands.append(v.strip())
    cands = cands or [""]
    distinct = len(set(cands)); traj["n_distinct_candidates"] = distinct
    if len(cands) > 1 and distinct > 1:
        ens = await tagged("ensemble", T, lambda: sce(solutions=cands))
        draft = ens["response"] if ens and ens.get("response") and str(ens["response"]).strip() else cands[0]
        traj["ensemble_called"] = True
    else:
        draft = cands[0]; traj["ensemble_called"] = False
    final = draft
    if plan["review"]:
        rv = await tagged("review", T, lambda: custom("review")(input=problem + ctx + "\n\nDraft answer:\n" + draft + "\n\nNow output the final answer:", instruction=T["review"]["prompt"]))
        r = rv.get("response") or ""
        if r.strip():
            final = r.strip()
        traj["review_changed"] = final.strip() != draft.strip()
    return final or ""

async def compose(bench, task, T, exp, feats, LF, traj):
    llm = LF("composer")
    if os.environ.get("SYMBIOSYS_FORCE_DEFAULTS"):
        p = M.defaults(bench, T); p["parsed"] = True; p["reason"] = "forced template defaults (no composer)"
        traj["plan"] = p; traj["features"] = feats; return p
    if os.environ.get("SYMBIOSYS_FORCE_PARAMS"):
        p, _ = M.coerce_params(bench, T, json.loads(os.environ["SYMBIOSYS_FORCE_PARAMS"])); p["parsed"] = True; p["reason"] = "forced global plan (conditions stripped, no composer)"
        traj["plan"] = p; traj["features"] = feats; return p
    if os.environ.get("SYMBIOSYS_ALLON"):
        mx = {st["param"]: (True if st["type"] == "bool" else st["range"][1]) for st in M.steps(bench) if st["param"]}
        p, _ = M.coerce_params(bench, T, mx, ignore_availability=True); p["parsed"] = True; p["reason"] = "menu all-on (no composer)"
        traj["plan"] = p; traj["features"] = feats; return p
    if not M.has_choice(bench, T):
        p = M.defaults(bench, T); p["parsed"] = True; p["reason"] = "no choice available (composer skipped)"
        traj["plan"] = p; traj["features"] = feats; traj["composer_skipped"] = True; return p
    txt = await tagged("composer", T, lambda: llm(COMPOSER_PROMPT.format(kind=M.MENU[M.family(bench)]["task_kind"], template=M.render_template_for_composer(bench, T, exp),
                                           features=json.dumps(feats), task=task, schema=M.params_schema(bench, T))))
    d = parse_json_obj(txt)
    p, ok = M.coerce_params(bench, T, d)
    p["parsed"] = ok
    if ok:
        p["matched_rules"] = d.get("matched_rules", []); p["reason"] = str(d.get("reason", ""))[:300]
    traj["plan"] = p; traj["features"] = feats
    return p


def main(bench, item_id, out):
    ds = DSN[bench]
    import app_datasets as NBB
    entry_point = None; n_tests = 0; extra = {}
    if bench == "hotpotqa":
        import subprocess
        case = str(item_id)
        t = json.loads(subprocess.run(["python3", "-c", TI.HQ_LOADER + "; from get_task import get_task; print(json.dumps(get_task(sys.argv[1])))", case], capture_output=True, text=True, check=True).stdout)
        problem = t["user"]; extra = {"question": t.get("question")}
    elif bench == "bcp":
        case = str(item_id)
        urllib.request.urlopen(os.environ.get("AFLOW_BCP_RETRIEVER", "http://127.0.0.1:8091") + "/stats", timeout=30).read()
        t = NBB.sys_py(NBB.BCP_TASK, case); problem = t["user"]; extra = {"question": t["question"]}
    elif bench == "foqa":
        case = str(item_id)
        urllib.request.urlopen(os.environ.get("FOQA_TOOLS_URL", "http://127.0.0.1:8095") + "/health", timeout=30).read()
        t = NBB.foqa_py(NBB.FOQA_TASK, case); problem = t["user"]; extra = {"question": t["question"]}
    elif bench == "tp":
        assert NBB.tp_mode() == "tools"
        urllib.request.urlopen(os.environ.get("TP_TOOLS_URL", "http://127.0.0.1:8096") + "/health", timeout=30).read()
        case = str(item_id); problem, it = NBB.tp_input(case); extra = {"tp_mode": "tools", "query": it["query"]}
    else:
        import subprocess
        case = str(item_id)
        from public_tests import derive
        if bench == "bcb":
            t = json.loads(subprocess.run(["python3", f"{ROOT}/bench/bcb/get_task.py", case], capture_output=True, text=True, check=True).stdout)
            problem, entry_point = t["user"], t["entry_point"]
            tests = derive(problem)
        else:
            sys.path.insert(0, f"{ROOT}/bench/codepro"); import get_task as GT
            os.environ["AFLOW_PRO_ID"] = str(int(item_id))
            problem = GT.get_task(bench, int(item_id))["user"]
            tests = derive(problem) or ""
            item = [x for x in json.load(open(f"{ROOT}/bench/codepro/data/{bench}.json")) if int(x["id"]) == int(item_id)][0]
            entry_point = (re.findall(r"^\s*def\s+(\w+)\s*\(", item["new_problem"], re.M) or re.findall(r"^\s*def\s+(\w+)\s*\(", item["raw_problem"], re.M))[-1]
        os.environ["AFLOW_PUBLIC_TESTS_JSON"] = json.dumps(tests)
        n_tests = len(tests) if isinstance(tests, list) else (1 if tests else 0)
    tmpl_md5 = {}
    for f in ("operator.py", "op_prompt.py", "operator_an.py", "operator.json"):
        g = f"{AFLOW_WS}/workspace/{ds}/workflows/template/{f}"
        if os.path.exists(g): tmpl_md5[f] = hashlib.md5(open(g, "rb").read()).hexdigest()
    fz = json.load(open(f"{AH}/templates/datasets.json"))[bench]; assert fz["dataset"] == ds
    for f, m in fz["files_md5"].items():
        assert tmpl_md5.get(f) == m, f"installed {f} != shipped template (run symbiosys/aflow/setup.sh)"
    extra["template_md5_checked_vs_frozen"] = True
    extra["template_md5"] = tmpl_md5
    op = importlib.import_module(f"workspace.{ds}.workflows.template.operator")
    if bench == "foqa":
        op.NB_CASE.set(case)
    if os.environ.get("SYMBIOSYS_SEED"):
        state = {"template": M.seed_template(bench, tiered=bool(os.environ.get("SYMBIOSYS_PER_STEP_TIERS"))), "experience": ""}
    else:
        state = json.load(open(os.environ["SYMBIOSYS_STATE"]))
    T, errs = M.validate_template(bench, state["template"], force_tiered=(bool(os.environ.get("SYMBIOSYS_PER_STEP_TIERS")))); assert not errs, errs
    fzo = os.path.join(os.path.dirname(os.environ.get("SYMBIOSYS_STATE", "/nonexistent")), "FROZEN.json")
    if os.path.exists(fzo):
        fo = json.load(open(fzo)); extra.update({"frozen_variant": fo.get("variant"), "frozen_learning_scenario": fo.get("learning_scenario"), "frozen_round": fo.get("frozen_round"),
                                                   "frozen_state_md5": fo.get("state_md5"), "frozen_sanitised": fo.get("sanitised", False)})
    exp = state.get("experience_for_composer", state.get("experience", "")) or ""
    llm_cfg = LLMsConfig.default().get(os.environ.get("AFLOW_EXEC_MODEL", "L"))
    sys.path.insert(0, f"{ROOT}/harness/common"); import sys_backend as SB
    llm_cfg.base_url = SB.base_url(llm_cfg.base_url); llm_cfg.model = SB.model_for(False, llm_cfg.model)
    t0 = time.time(); status = "completed"; pred = ""; errs = []; traj = {}; tier_info = {}
    for a in range(5):
        LF, tier_info = make_llm_factory(llm_cfg, T, SB.backend(), create_llm_instance); traj = {}; CALL_META.clear()
        try:
            if bench == "tp":
                pred = asyncio.run(run_tp(bench, problem, T, exp, op, LF, traj))
            elif M.family(bench) == "qa":
                pred = asyncio.run(run_qa(bench, problem, T, exp, op, LF, traj))
            else:
                pred = asyncio.run(run_code(bench, problem, entry_point, n_tests, T, exp, op, LF, traj))
            break
        except Exception as e:
            errs.append(f"{type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-800:]}"); time.sleep(1)
    else:
        status = "error:" + (errs[-1][:300] if errs else "unknown")
    answer = pred if isinstance(pred, str) else str(pred or "")
    if bench in M.CODE:
        from scripts.utils.sanitize import sanitize
        sc = sanitize(code=pred, entrypoint=entry_point) if pred else ""
        answer = f"```python\n{sc}\n```" if sc.strip() else (pred or "")
    calls = AL.CALL_LOG
    if tier_info.get("tiered"):
        metas = CALL_META[-len(calls):] if calls else []
        for c, m in zip(calls[-len(metas):] if metas else [], metas):
            c["tier"] = m.get("tier"); c["step"] = m.get("step"); c["max_tokens_cap"] = m.get("max_tokens")
        tier_counts = {}
        for c in calls:
            k = c.get("tier", "L") if tier_info.get("backend") != "hw" else f"auto->{c.get('model')}"
            tier_counts[k] = tier_counts.get(k, 0) + 1
        def price_tier(c):
            t = c.get("tier"); return t if t in TI.TIERS else (c.get("model") if c.get("model") in TI.TIERS else "L")
        gpu = round(sum(TI.gpu_s(price_tier(c), c["out"]) for c in calls), 4)
        extra["tiers"] = {**tier_info, "gpu_s": gpu, "out_tokens": sum(c["out"] for c in calls), "tier_counts": tier_counts,
                       "price_per_1k": TI.TIER_PRICE_PER_1K, "price_source": TI.TIER_PRICE_SOURCE,
                       "steps": {c.get("step"): c.get("tier") for c in calls if c.get("step")}}
    res = {"bench": bench, "case_id": case, "item_id": int(item_id) if bench == "humaneval_pro" else case, "status": status, "answer_text": answer,
           "n_llm_calls": len(calls), "calls": calls, "wall_s": round(time.time() - t0, 2),
           "meta": {"system": "symbiosys_stage1", "frontend_code": "symbiosys/stage1/executor.py", "state_md5": hashlib.md5(json.dumps(state, sort_keys=True).encode()).hexdigest(),
                    "traj": traj, "attempts": len(errs) + (status == "completed"), "attempt_errors": errs, "entry_point": entry_point,
                    "raw_prediction": pred, "prompt_tokens": sum(c["in"] for c in calls), "completion_tokens": sum(c["out"] for c in calls), **extra}}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[3])
    os.environ.setdefault("AFLOW_CALLS_JSONL", out + ".calls.jsonl")
    if os.path.exists(os.environ["AFLOW_CALLS_JSONL"]): os.remove(os.environ["AFLOW_CALLS_JSONL"])
    main(sys.argv[1], sys.argv[2], out)
