"""Per-application step menus for the Stage I learner.

A learning state = TEMPLATE (a fixed step menu; the teacher edits step prompts, defaults and flow notes) + EXPERIENCE
(application-level conditional principles, text). A step whose prompt is empty is not available to the composer (as in AFlow,
capability is added by the optimizer writing a prompt); steps backed by AFlow operator prompts (ScEnsemble, Test) are always
available. The seed is AFlow's round-1 workflow: one operator call with an empty instruction.
Pure stdlib; imported by executor.py and learn.py."""
import json, os, re

CODE = ("humaneval_pro", "bcb")

MENU = {
 "code": {
   "task_kind": "Python code generation graded by hidden unit tests",
   "steps": [
     {"name": "plan", "param": "plan", "type": "bool", "needs_prompt": True,
      "what": "one Custom LLM call (your prompt + the problem) whose text output is appended to the generation input as an implementation plan"},
     {"name": "generate", "param": "n_samples", "type": "int", "range": [1, 3], "needs_prompt": True, "seed_prompt": "", "always": True,
      "what": "n_samples independent CustomCodeGenerate calls run IN PARALLEL (your prompt + the problem [+ plan]); each returns code. With an empty prompt this is exactly AFlow's round-1 workflow"},
     {"name": "ensemble", "param": None, "needs_prompt": False,
      "what": "when n_samples > 1 and the candidates differ: one ScEnsemble call (AFlow's official self-consistency prompt) picks the most consistent candidate; identical candidates skip the call"},
     {"name": "review", "param": "review", "type": "bool", "needs_prompt": True,
      "what": "one Custom LLM call (your prompt + problem + draft code) that outputs a corrected complete solution; replaces the draft when it contains code"},
     {"name": "test", "param": "test_loops", "type": "int", "range": [0, 3], "needs_prompt": False,
      "what": "AFlow's official Test operator: run the public docstring example tests (no LLM when they pass); on failure one reflection+repair LLM call (official prompt) per loop, up to test_loops loops; 0 = skip"},
     {"name": "fail_resample", "param": "fail_resample", "type": "bool", "needs_prompt": False,
      "what": "if the public tests still fail after test: one fresh CustomCodeGenerate call (generate prompt, no plan) tested once; kept only if it passes"},
   ],
   "params": {"plan": False, "n_samples": 1, "review": False, "test_loops": 0, "fail_resample": False},
 },
 "tp": {
   "task_kind": "travel planning with database tools graded by the official constraint checker",
   "steps": [
     {"name": "gather", "param": "gather_rounds", "type": "int", "range": [0, 3], "needs_prompt": True,
      "what": "gather_rounds rounds; each = one Custom LLM call (your prompt + the request + everything gathered so far) that writes tool actions in the official syntax (FlightSearch[A, B, YYYY-MM-DD], AccommodationSearch[City], RestaurantSearch[City], AttractionSearch[City], GoogleDistanceMatrix[A, B, self-driving|taxi], CitySearch[State]); all actions are executed concurrently by the deterministic TravelTools operator and the observations are appended to the gathered information"},
     {"name": "digest", "param": "digest", "type": "bool", "needs_prompt": True,
      "what": "one Custom LLM call (your prompt + request + gathered information) whose output (e.g. constraint summary / filtered candidates) is given to the planner and the reviewer"},
     {"name": "plan", "param": "n_samples", "type": "int", "range": [1, 3], "needs_prompt": True, "seed_prompt": "", "always": True,
      "what": "n_samples parallel Custom calls writing the day-by-day plan (your prompt + request [+ digest] [+ gathered information]). Always runs. With an empty prompt and no gathered information this is exactly AFlow's round-1 workflow (the bare request)"},
     {"name": "ensemble", "param": None, "needs_prompt": False,
      "what": "when n_samples > 1 and the drafts differ: one ScEnsemble call (official prompt) picks the most consistent draft"},
     {"name": "extra_actions", "param": "extra_actions", "type": "bool", "needs_prompt": True,
      "what": "one Custom LLM call (your prompt + request + draft plan) writing further tool actions (e.g. data for every leg of the draft); executed by TravelTools; results appended to the gathered information before review"},
     {"name": "review", "param": "review", "type": "bool", "needs_prompt": True,
      "what": "one Custom LLM call (your prompt + request [+ digest] + gathered information + draft) that audits and outputs the final plan; if its output contains the line 'FINAL PLAN:' only the text after it (from 'Day 1:') is kept"},
   ],
   "params": {"gather_rounds": 0, "digest": False, "n_samples": 1, "extra_actions": False, "review": False},
 },

 "qa": {
   "task_kind": "question answering (short factual answers graded against gold)",
   "steps": [
     {"name": "gather", "param": "gather_rounds", "type": "int", "range": [0, 3], "needs_prompt": True, "only": ["bcp", "foqa"],
      "what": "gather_rounds rounds; each = one Custom LLM call (your prompt + the question + everything gathered so far) that writes search queries, ONE PER LINE (at most max_queries are used); all queries are run IN PARALLEL by the deterministic search operator (BCP: the official BrowseComp-Plus search, top-5 hits with docid and snippet; FanOutQA: offline Wikipedia search returning the best page's text and the other hits) and the results are appended to the gathered information; a later round sees the earlier results (multi-hop)"},
     {"name": "query_fanout", "param": "max_queries", "type": "int", "range": [1, 8], "needs_prompt": False, "only": ["bcp", "foqa"], "tied_to": "gather",
      "what": "fan-out width of each gather round: at most max_queries of the written queries are executed, in parallel"},
     {"name": "read_docs", "param": "read_docs", "type": "int", "range": [0, 3], "needs_prompt": False, "only": ["bcp"],
      "what": "after gathering: fetch the full text (truncated to 5000 chars each) of the read_docs most frequently returned docids with the official get_document tool (no LLM) and append them to the gathered information"},
     {"name": "digest", "param": "digest", "type": "bool", "needs_prompt": True,
      "what": "one Custom LLM call (your prompt + question + gathered information) that condenses the gathered information ONCE; when on, DECOMPOSE / ANSWER / REVIEW read this digest INSTEAD of the full gathered text (the prefill of every later step shrinks to the digest size)"},
     {"name": "decompose", "param": "decompose", "type": "bool", "needs_prompt": True,
      "what": "one Custom LLM call (your prompt + question [+ gathered information]) whose output (e.g. sub-questions, entities to resolve, a reasoning sketch) is prepended to the answer step input"},
     {"name": "recall", "param": "recall", "type": "bool", "needs_prompt": False,
      "what": "one AnswerGenerate call (AFlow's official step-by-step reasoning operator on the question [+ gathered information]); its answer is added as an extra candidate for the ensemble (or used as the draft when n_samples is 1 and the candidates differ)"},
     {"name": "answer", "param": "n_samples", "type": "int", "range": [1, 3], "needs_prompt": True, "seed_prompt": "", "always": True,
      "what": "n_samples parallel Custom calls (your prompt + question [+ decomposition] [+ gathered information]) producing the answer. Always runs. With an empty prompt and nothing gathered this is exactly AFlow's round-1 workflow"},
     {"name": "ensemble", "param": None, "needs_prompt": False,
      "what": "when there are >1 distinct candidates: one ScEnsemble call (official prompt) picks the most consistent one"},
     {"name": "review", "param": "review", "type": "bool", "needs_prompt": True,
      "what": "one Custom LLM call (your prompt + question + gathered information + draft answer) that outputs the final answer (verification / formatting); replaces the draft when non-empty"},
   ],
   "params": {"gather_rounds": 0, "max_queries": 4, "read_docs": 0, "digest": False, "decompose": False, "recall": False, "n_samples": 1, "review": False},
 },
}
FAMILY = {"humaneval_pro": "code", "bcb": "code", "tp": "tp", "hotpotqa": "qa", "bcp": "qa", "foqa": "qa"}
QA_TOOLS = {"hotpotqa": None, "bcp": "bcp", "foqa": "wiki"}


def steps(bench):
    return [s for s in MENU[family(bench)]["steps"] if not s.get("only") or bench in s["only"]]


def params(bench):
    return {s["param"]: MENU[family(bench)]["params"][s["param"]] for s in steps(bench) if s["param"]}


def family(bench):
    return FAMILY[bench]


TIERS = ("S", "M", "L")


def is_tiered(t):
    return bool(isinstance(t, dict) and t.get("_tiered"))


def seed_template(bench, tiered=False):
    """AFlow round 1: one operator call with an empty instruction; nothing else available. tiered: every step (and the composer) carries a
    default model tier (L = AFlow's condition) and an optional max_tokens cap (None = the global 32k cap)."""
    m = {"steps": steps(bench), "params": params(bench)}
    t = {"flow_notes": "Seed: a single generation call with no instruction (AFlow's initial workflow)."}
    for s in m["steps"]:
        d = {}
        if s["needs_prompt"]:
            d["prompt"] = s.get("seed_prompt", "")
        elif not s.get("tied_to"):
            d["enabled"] = False
        if s["param"]:
            d["default"] = m["params"][s["param"]]
        if tiered and not s.get("tied_to"):
            d["tier"] = "L"; d["max_tokens"] = None
        t[s["name"]] = d
    if tiered:
        t["composer"] = {"tier": "L", "max_tokens": None}; t["_tiered"] = True
    return t


def validate_template(bench, t, force_tiered=False):
    """-> (template, errors). Coerces types/ranges; errors are fatal (missing step keys etc.). force_tiered: keep the per-step tier/max_tokens
    fields even if the optimizer's output dropped the "_tiered" marker (sticky within a tiered run)."""
    m = {"steps": steps(bench), "params": params(bench)}; errs = []
    if not isinstance(t, dict):
        return None, ["template is not a JSON object"]
    out = {"flow_notes": str(t.get("flow_notes", ""))[:3000]}
    tiered = is_tiered(t) or bool(force_tiered)

    def tier_fields(d, o):
        tv = str(d.get("tier", "L")).strip().upper()[:1]
        if tv not in TIERS:
            errs.append(f"tier {d.get('tier')!r} not in S/M/L"); tv = "L"
        o["tier"] = tv
        mt = d.get("max_tokens")
        if mt in (None, "", "null", "none", "None"):
            o["max_tokens"] = None
        else:
            try:
                o["max_tokens"] = max(256, min(32768, int(mt)))
            except Exception:
                errs.append(f"max_tokens {mt!r} not an int"); o["max_tokens"] = None
    if tiered:
        out["_tiered"] = True; c = t.get("composer") or {}; out["composer"] = {}; tier_fields(c if isinstance(c, dict) else {}, out["composer"])
    for s in m["steps"]:
        d = t.get(s["name"])
        if d is None:
            d = {}
        if not isinstance(d, dict):
            errs.append(f"step {s['name']} is not an object"); d = {}
        o = {}
        if not s["needs_prompt"] and not s.get("tied_to"):
            e = d.get("enabled", False)
            o["enabled"] = bool(e) if isinstance(e, (bool, int)) else str(e).lower() in ("true", "1", "yes")
        if s["needs_prompt"]:
            p = d.get("prompt", "")
            if not isinstance(p, str):
                errs.append(f"{s['name']}.prompt is not a string"); p = ""
            if len(p) > 8000:
                errs.append(f"{s['name']}.prompt longer than 8000 chars"); p = p[:8000]
            o["prompt"] = p
        if s["param"]:
            v = d.get("default", m["params"][s["param"]])
            if s["type"] == "bool":
                v = bool(v) if isinstance(v, (bool, int)) else str(v).lower() in ("true", "1", "yes")
            else:
                try:
                    v = int(v)
                except Exception:
                    errs.append(f"{s['name']}.default not an int"); v = m["params"][s["param"]]
                v = max(s["range"][0], min(s["range"][1], v))
            o["default"] = v
        if tiered and not s.get("tied_to"):
            tier_fields(d, o)
        out[s["name"]] = o
    return out, errs


def tier_steps(bench, t):
    """steps whose LLM calls carry a tier in a tiered template (all menu steps that are not tied parameters) + the composer"""
    return [s["name"] for s in steps(bench) if not s.get("tied_to")] + ["composer"]


def step_tier(t, name):
    return (t.get(name) or {}).get("tier", "L") if is_tiered(t) else "L"


def step_max_tokens(t, name):
    return (t.get(name) or {}).get("max_tokens") if is_tiered(t) else None


def available(bench, t):
    """steps the composer may enable"""
    m = {"steps": steps(bench)}
    av = {}
    byname = {}
    for s in m["steps"]:
        d = t.get(s["name"]) or {}
        if s.get("tied_to"):
            a = byname.get(s["tied_to"], False)
        elif s["needs_prompt"]:
            a = bool(s.get("always")) or bool(str(d.get("prompt", "")).strip())
        else:
            a = bool(d.get("enabled", False))
        byname[s["name"]] = a
        av[s["param"] or s["name"]] = a
    return av


def has_choice(bench, t):
    """does the composer have any decision to make? (False at the seed: ours r0 == AFlow round 1 by construction, no composer call)"""
    av = available(bench, t)
    for s in steps(bench):
        if not s["param"]:
            continue
        if not av[s["param"]]:
            continue
        if s.get("always"):
            if av.get("ensemble"):
                return True
            continue
        return True
    return False


def defaults(bench, t):
    m = {"steps": steps(bench)}
    return {s["param"]: t[s["name"]]["default"] for s in m["steps"] if s["param"]}


def coerce_params(bench, t, d, ignore_availability=False):
    """composer output -> valid per-task params (unavailable steps forced off/0; always-on steps forced >= 1; n_samples > 1 only with ENSEMBLE);
    tiered: per-step tier overrides `<step>_tier` in S/M/L (default = the template's tier)"""
    m = {"steps": steps(bench)}; av = available(bench, t); p = defaults(bench, t); ok = isinstance(d, dict)
    if ignore_availability:
        av = {k: True for k in av}
    if is_tiered(t):
        for name in tier_steps(bench, t):
            if name == "composer":
                continue
            v = str((d or {}).get(f"{name}_tier", step_tier(t, name)) if ok else step_tier(t, name)).strip().upper()[:1]
            p[f"{name}_tier"] = v if v in TIERS else step_tier(t, name)
    for s in m["steps"]:
        k = s["param"]
        if not k:
            continue
        if ok and k in d:
            v = d[k]
            if s["type"] == "bool":
                v = bool(v) if isinstance(v, (bool, int)) else str(v).lower() in ("true", "1", "yes")
            else:
                try:
                    v = int(v)
                except Exception:
                    v = p[k]
                v = max(s["range"][0], min(s["range"][1], v))
            p[k] = v
        if not av[k]:
            p[k] = False if s["type"] == "bool" else (max(1, s["range"][0]) if s.get("always") else 0)
        if s.get("always") and s["type"] == "int":
            p[k] = max(1, p[k])
            if not av.get("ensemble"):
                p[k] = 1
    return p, ok


def render_menu(bench, tiered=False):
    m = {"steps": steps(bench)}
    lines = []
    if tiered:
        lines.append("- Every step below (and the COMPOSER) has a default MODEL TIER `tier` in {S, M, L} (default L = AFlow's condition) and an optional "
                     "`max_tokens` cap (int, None = the global 32768 cap). Template fields per step: \"tier\", \"max_tokens\"; the composer entry is "
                     "{\"composer\": {\"tier\": .., \"max_tokens\": ..}}. A tier-DOWN is a removal (justify from successes: the step succeeds regardless of "
                     "tier); a tier-UP is an addition (justify from failures). Experience rules may set `<step>_tier` per task class. Any S step should "
                     "carry a max_tokens cap (S's failure mode is runaway length). Cost of a call = tier price x output tokens (GPU-s).")
        if os.environ.get("SYMBIOSYS_PER_STEP_TIERS2"):
            lines[-1] = lines[-1].replace("Cost of a call = tier price x output tokens (GPU-s).",
                                          "COST of a call = its PREDICTED ONLINE LATENCY under the evaluation load (seconds) = a[tier] + prompt_tokens/PF[tier] + output_tokens x d[tier]; "
                                          "sequential calls add their full time, parallel calls of one step add only the slowest; prompt tokens (prefill) ARE paid; see the JCT MODEL block.")
    for s in m["steps"]:
        par = f"composer parameter `{s['param']}`" + (f" in {s['range']}" if s.get("range") else " (true/false)") if s["param"] else "no parameter (automatic)"
        how = ("Available once its prompt in the template is non-empty." if s["needs_prompt"] and not s.get("always") else
               "Always available (the seed step); its prompt is the instruction prepended to the task." if s.get("always") else
               f"Available together with {s['tied_to'].upper()}." if s.get("tied_to") else
               "Uses AFlow's official operator prompt; available once the template sets its \"enabled\": true.")
        lines.append(f"- {s['name'].upper()}: {s['what']}. {par}. {how}")
    return "\n".join(lines)


def render_template_for_composer(bench, t, exp):
    m = {"steps": steps(bench)}; av = available(bench, t)
    lines = [f"FLOW NOTES: {t.get('flow_notes', '')}", "", "STEPS (fixed menu; defaults come from the template):"]
    for s in m["steps"]:
        k = s["param"]
        st = ""
        if k:
            st = f" | default {k}={json.dumps(t[s['name']]['default'])}" + ("" if av[k] else " | NOT AVAILABLE (not enabled in the template): must stay off / at its minimum")
            if s.get("always") and not av.get("ensemble"):
                st += " | n_samples must be 1 (ENSEMBLE not enabled)"
        elif s["name"] == "ensemble":
            st = " | enabled" if av.get("ensemble") else " | NOT ENABLED"
        pr = (t[s["name"]].get("prompt") or "").strip() if s["needs_prompt"] else ""
        ps = f" | prompt: {' '.join(pr.split())[:260]}{'...' if len(pr) > 260 else ''}" if pr else ""
        tl = f" | default model tier {step_tier(t, s['name'])}" + (f", max_tokens {step_max_tokens(t, s['name'])}" if step_max_tokens(t, s['name']) else "") if is_tiered(t) and not s.get("tied_to") else ""
        lines.append(f"- {s['name'].upper()}: {s['what']}{st}{ps}{tl}")
    if is_tiered(t):
        lines.append("- MODEL TIERS: S (small, 1 GPU), M (medium, 1 GPU), L (large, 2 GPUs). Each step runs on its default tier unless an EXPERIENCE rule tells you to set `<step>_tier` for this task; S is cheapest but may truncate long outputs.")
    lines += ["", "EXPERIENCE (bench-level conditional rules; apply the rules whose conditions match this task; otherwise keep the defaults):",
              exp.strip() or "(none yet)"]
    return "\n".join(lines)


def params_schema(bench, t=None):
    m = {"steps": steps(bench)}
    parts = []
    for s in m["steps"]:
        if s["param"]:
            parts.append(f'"{s["param"]}": ' + ("true|false" if s["type"] == "bool" else "|".join(str(i) for i in range(s["range"][0], s["range"][1] + 1))))
    if t is not None and is_tiered(t):
        for s in m["steps"]:
            if not s.get("tied_to"):
                parts.append(f'"{s["name"]}_tier": "S"|"M"|"L" (omit to keep the default)')
    return "{" + ", ".join(parts) + ', "matched_rules": [rule numbers applied], "reason": "<one short sentence>"}'


RULE_SUPPORT = re.compile(r"\[support:\s*([^\]]*)\]", re.I)


def filter_experience(exp, min_support=2):
    """Each rule line must end with [support: Txx, Tyy]; rules with fewer than min_support distinct cases are dropped.
    -> (experience_for_composer (tags stripped), kept_rules_with_tags, dropped_lines)"""
    kept, kept_tagged, dropped = [], [], []
    for ln in exp.strip().splitlines():
        if not ln.strip():
            continue
        m = RULE_SUPPORT.search(ln)
        tags = sorted(set(re.findall(r"T\d{2}", m.group(1)))) if m else []
        if len(tags) >= min_support:
            kept.append(RULE_SUPPORT.sub("", ln).rstrip())
            kept_tagged.append(ln.strip())
        else:
            dropped.append(ln.strip())
    out = []
    n = 0
    for ln in kept:
        s = re.sub(r"^\s*\d+[\.\)]\s*", "", ln)
        n += 1; out.append(f"{n}. {s}")
    return "\n".join(out), kept_tagged, dropped


def task_features(bench, task, n_tests=None):
    if family(bench) == "code":
        f = {"task_chars": len(task), "n_public_tests": n_tests, "n_functions_defined": len(re.findall(r"^\s*def\s+\w+\s*\(", task, re.M)),
             "has_docstring_examples": bool(re.search(r">>>", task))}
        if bench == "bcb":
            f["imports_mentioned"] = sorted(set(re.findall(r"^\s*(?:import|from)\s+([\w\.]+)", task, re.M)))[:8]
        return f
    if family(bench) == "qa":
        q = task
        if bench == "hotpotqa":
            qq = q.split("Question:")[-1].split("Answer:")[0].strip() if "Question:" in q else q
            return {"question_chars": len(qq), "comparison_question": bool(re.search(r"\b(same|different|both|which|more|less|older|younger|earlier|later|first|than)\b", qq, re.I)),
                    "yes_no_question": bool(re.match(r"^(Were|Was|Is|Are|Do|Does|Did|Can|Has|Have)\b", qq)), "n_context_paragraphs": q.count("\n") if "Context:" in q else None}
        qq = q.split("[Question]:")[-1].strip() if "[Question]:" in q else q
        return {"question_chars": len(qq), "asks_for_list_or_table": bool(re.search(r"\b(each|all|every|list|table|which of)\b", qq, re.I)),
                "numeric_answer_expected": bool(re.search(r"\b(how many|how much|what year|when|population|total|average|sum|percentage|number of)\b", qq, re.I)),
                "n_named_entities_approx": len(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", qq)), "superlative": bool(re.search(r"\b(largest|smallest|highest|lowest|first|last|most|least|longest|oldest|newest)\b", qq, re.I))}
    q = task
    m = re.search(r"(\d+)[- ]day", q)
    f = {"days": int(m.group(1)) if m else None,
         "n_cities_requested": (int(re.search(r"(\d+)\s+cities", q).group(1)) if re.search(r"(\d+)\s+cities", q) else 1),
         "people": (int(re.search(r"(?:for|of|group of)\s+(\d+)\s+(?:people|person|friends|members)", q).group(1)) if re.search(r"(?:for|of|group of)\s+(\d+)\s+(?:people|person|friends|members)", q) else (1 if re.search(r"\b(solo|myself|alone|one person)\b", q, re.I) else None)),
         "budget_mentioned": bool(re.search(r"\$\s?[\d,]+", q)),
         "constraint_keywords": sorted(k for k in ("pet", "smok", "part", "children", "visitor", "entire room", "private room", "shared room", "cuisine", "no flight", "self-driving", "no self", "flights", "vegan", "vegetarian")
                                       if k in q.lower())}
    return f
