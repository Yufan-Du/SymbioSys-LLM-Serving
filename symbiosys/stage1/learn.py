"""SymbioSys Stage I learner (offline workflow and principle learning for one application).

Starts from the same minimal seed as AFlow. Every round the teacher model selects a parent version (softmax over scores),
proposes edits to the workflow template and to the task-conditioned principles (adding and removing steps), and the new
version is run on the 20 offline items with the per-task composer. After the last round the top-3 versions are run twice
more and the best three-run mean is frozen.
usage: learn.py <app> learn     -> $WORK/runs/stage1/<app>/r0 (seed) .. r<ROUNDS>, tree.json, frozen.json
       learn.py <app> freeze3   -> re-run the top-3 versions twice and freeze the best three-run mean
       learn.py <app> publish   -> copy the frozen state to $SYMBIOSYS_WORK/stage1_frozen/<app>/
env: SYMBIOSYS_ROUNDS (20), SYMBIOSYS_CONC (8), SYMBIOSYS_RUNS (runs dir), SYMBIOSYS_ITEMS_N (debug: first n items),
     SYMBIOSYS_TEACHER_URL (teacher proxy base URL, see symbiosys/teacher_proxy.py)."""
import json, math, os, random, re, subprocess, sys, time, urllib.request, urllib.error
ROOT = os.environ.get('SYMBIOSYS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get('SYMBIOSYS_WORK') or os.path.join(ROOT, 'work')
os.environ.setdefault('SYMBIOSYS_ROOT', ROOT)
os.environ.setdefault('SYMBIOSYS_WORK', WORK)
from concurrent.futures import ThreadPoolExecutor
V2 = f'{ROOT}/symbiosys/stage1'
AH = f'{ROOT}/symbiosys/aflow'
sys.path.insert(0, V2)
sys.path.append(AH)
import menu as M
import leak_gate as LG
import step_tiers as TI
BENCH = sys.argv[1]
GATE_DS = {'humaneval_pro': 'T0HEPro', 'bcb': 'T0BCB', 'tp': 'NBTravelPlanner', 'hotpotqa': 'T0HotpotQA', 'bcp': 'NBBCP', 'foqa': 'NBFanOutQA'}[BENCH]
ITEMS = open(f'{ROOT}/bench/splits/offline/{BENCH}.txt').read().split()
if os.environ.get('SYMBIOSYS_ITEMS_N'):
    ITEMS = ITEMS[:int(os.environ['SYMBIOSYS_ITEMS_N'])]
RUNS = os.environ.get('SYMBIOSYS_RUNS', f'{WORK}/runs/stage1/{BENCH}')
ROUNDS = int(os.environ.get('SYMBIOSYS_ROUNDS', '20'))
CONC = int(os.environ.get('SYMBIOSYS_CONC', '8'))
TEACHER_URL = os.environ.get('SYMBIOSYS_TEACHER_URL', 'http://127.0.0.1:8340') + f'/job/stage1_{BENCH}/v1/chat/completions'
SCORE = {'humaneval_pro': "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/codepro'); from eval_case import eval_case; print(json.dumps(eval_case('humaneval_pro', int(sys.argv[1]), open(sys.argv[2]).read())))", 'bcb': "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/bcb'); from eval_case import eval_case; print(json.dumps(eval_case(sys.argv[1], open(sys.argv[2]).read())))", 'hotpotqa': TI.HQ_LOADER + '; from eval_case import eval_case; print(json.dumps(eval_case(sys.argv[1], open(sys.argv[2]).read())))', 'bcp': "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/bcp'); from eval_case import eval_case; from get_task import gt; r=eval_case(sys.argv[1], open(sys.argv[2]).read()); r['gold']=gt()[str(sys.argv[1])]['answer']; print(json.dumps(r, default=str))"}
FOQA_PY = f'{WORK}/venvs/fanoutqa/bin/python'
FOQA_SCORE = "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/foqa'); from foqa_common import score, DEV; s=score(sys.argv[1], open(sys.argv[2]).read()); s['gold']=DEV[sys.argv[1]]['answer']; print(json.dumps(s, default=str))"
PARAMS = list(M.params(BENCH))
BINARY = BENCH not in ('hotpotqa', 'foqa', 'tp')
os.makedirs(RUNS, exist_ok=True)

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)
_TASK = {}

def task_text(iid):
    if iid not in _TASK:
        if BENCH == 'tp':
            _TASK[iid] = json.load(open(f'{WORK}/data/travelplanner/train/travelplanner_train_dataset.json'))[int(iid[1:])]['query']
        elif BENCH == 'bcb':
            _TASK[iid] = json.loads(subprocess.run(['python3', f'{ROOT}/bench/bcb/get_task.py', iid], capture_output=True, text=True, check=True).stdout)['user']
        elif BENCH == 'hotpotqa':
            t = json.loads(subprocess.run(['python3', '-c', TI.HQ_LOADER + '; from get_task import get_task; print(json.dumps(get_task(sys.argv[1])))', iid], capture_output=True, text=True, check=True).stdout)
            _TASK[iid] = t['user']
        elif BENCH == 'bcp':
            _TASK[iid] = json.loads(subprocess.run(['python3', '-c', "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/bcp'); from get_task import get_task; print(json.dumps(get_task(sys.argv[1])['user']))", iid], capture_output=True, text=True, check=True).stdout)
        elif BENCH == 'foqa':
            _TASK[iid] = json.loads(subprocess.run([FOQA_PY, '-c', "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/foqa'); from get_task import get_task; print(json.dumps(get_task(sys.argv[1])['user']))", iid], capture_output=True, text=True, check=True, cwd=f'{ROOT}/bench/foqa').stdout)
        else:
            _TASK[iid] = json.loads(subprocess.run(['python3', '-c', "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/codepro'); from get_task import get_task; print(json.dumps(get_task('humaneval_pro', int(sys.argv[1]))['user']))", iid], capture_output=True, text=True, check=True).stdout)
    return _TASK[iid]

def tp_render_plan(annotated_plan):
    try:
        days = eval(annotated_plan)[1]
    except Exception:
        return str(annotated_plan)[:3000]
    f = [('current_city', 'Current City'), ('transportation', 'Transportation'), ('breakfast', 'Breakfast'), ('attraction', 'Attraction'), ('lunch', 'Lunch'), ('dinner', 'Dinner'), ('accommodation', 'Accommodation')]
    return '\n\n'.join((f'Day {d.get('days')}:\n' + '\n'.join((f'{n}: {d.get(k, '-')}' for k, n in f)) for d in days))

def gold_log(iid, det, entry):
    """AFlow's OFFICIAL optimizer-log 'right_answer' for a failed item (as AFlow's optimizer sees it): gold only."""
    if BENCH == 'humaneval_pro':
        sol = [x for x in json.load(open(f'{ROOT}/bench/codepro/data/humaneval_pro.json')) if int(x['id']) == int(iid)][0]['new_solution']
        details = str(det.get('result_sanitized') or det.get('result_raw') or '')[:1500]
        return details + '\nCorrect Solution:\n' + 'def ' + str(entry) + '(params you should put here):\n\n' + sol
    if BENCH == 'bcb':
        it = json.loads(subprocess.run(['python3', '-c', "import sys,json; sys.path.insert(0,__import__('os').environ['SYMBIOSYS_ROOT']+'/bench/bcb'); from eval_case import get_item; it=get_item(sys.argv[1]); print(json.dumps({'s': it['code_prompt'] + it['canonical_solution']}))", iid], capture_output=True, text=True).stdout)['s']
        return json.dumps({'status': det.get('status'), 'details': det.get('details')}, default=str)[:1500] + '\nCorrect Solution:\n' + it
    if BENCH == 'hotpotqa':
        for f in (f'{ROOT}/bench/hotpotqa/data/hotpotqa_train_offline.jsonl',):
            if os.path.exists(f):
                for l in open(f):
                    r = json.loads(l)
                    if r['_id'] == iid:
                        return r['answer']
        return ''
    if BENCH in ('bcp', 'foqa'):
        return json.dumps(det.get('gold'), default=str)[:3000] if not isinstance(det.get('gold'), str) else det.get('gold')
    it = json.load(open(f'{WORK}/data/travelplanner/train/travelplanner_train_dataset.json'))[int(iid[1:])]
    return tp_render_plan(it['annotated_plan'])[:4000]

def score_case(iid, out, d):
    if BENCH == 'tp':
        sf = out + '.score.json'
        if not os.path.exists(sf):
            req = urllib.request.Request('http://127.0.0.1:8097/score', json.dumps({'case': iid, 'text': d.get('answer_text') or ''}).encode(), {'Content-Type': 'application/json'})
            json.dump(json.loads(urllib.request.urlopen(req, timeout=1800).read()), open(sf, 'w'))
        r = json.load(open(sf))
        return (1.0 if r.get('final') else 0.0, {'micro': r.get('micro'), 'cs_micro': r.get('cs_micro'), 'hard_micro': r.get('hard_micro'), 'delivered': r.get('delivered'), 'failed': sorted({x.split(':')[0] for x in r.get('failed') or []})})
    f = out + '.ans.txt'
    open(f, 'w').write(d.get('answer_text') or '')
    if BENCH == 'foqa':
        r = json.loads(subprocess.run([FOQA_PY, '-c', FOQA_SCORE, iid, f], capture_output=True, text=True, timeout=900, cwd=f'{ROOT}/bench/foqa').stdout.strip().splitlines()[-1])
        return (float(r['loose']), {'loose': r['loose'], 'strict': r['strict'], 'missing': r.get('missing'), 'gold': r.get('gold')})
    r = json.loads(subprocess.run(['python3', '-c', SCORE[BENCH], iid, f], capture_output=True, text=True, timeout=900).stdout.strip().splitlines()[-1])
    p = float(r['score']) if r.get('score') is not None else 1.0 if r.get('pass') else 0.0
    det = dict(r.get('detail') or {})
    if 'gold' in r:
        det['gold'] = r['gold']
    return (p, det)

def run_case(script, iid, out, env):
    for attempt in range(3):
        if not os.path.exists(out):
            subprocess.run([script, BENCH, iid, out], env=env, timeout=5400)
        if os.path.exists(out):
            try:
                d = json.load(open(out))
                break
            except Exception:
                os.remove(out)
        time.sleep(5)
    else:
        log('ERROR: case', iid, 'produced no output in', out)
        return {'item': iid, 'pass': 0, 'score': 0.0, 'status': 'error:no_output', 'calls': 0, 'in': 0, 'out': 0, 'wall': None, 'params': {}, 'composer_parsed': None, 'matched_rules': None, 'features': None, 'traj': {}, 'entry': None, 'gold_log': None}
    try:
        p, det = score_case(iid, out, d)
    except Exception as e:
        log('ERROR: scoring', iid, repr(e)[:200])
        p, det = (0.0, {'score_error': repr(e)[:200]})
    c = d.get('calls') or []
    tr = (d.get('meta') or {}).get('traj') or {}
    plan = tr.get('plan') or {}
    tier_meta = (d.get('meta') or {}).get('tiered') or {}
    gpu = tier_meta.get('gpu_s') if tier_meta else round(sum((TI.gpu_s(x.get('tier') if x.get('tier') in TI.TIERS else 'L', x['out']) for x in c)), 4)
    rec = {'item': iid, 'pass': int(p >= 1.0), 'score': round(p, 4), 'status': d.get('status'), 'calls': len(c), 'in': sum((x['in'] for x in c)), 'out': sum((x['out'] for x in c)), 'gpu_s': gpu, 'tiers': tier_meta.get('tier_counts') or ({'L': len(c)} if c else {}), 'step_tiers': tier_meta.get('steps') or {}, 'prediction': (d.get('answer_text') or '')[:600], 'wall': d.get('wall_s'), 'params': {k: plan.get(k) for k in PARAMS}, 'composer_parsed': plan.get('parsed'), 'matched_rules': plan.get('matched_rules'), 'features': tr.get('features'), 'traj': {k: v for k, v in tr.items() if k not in ('plan', 'features')}, 'entry': (d.get('meta') or {}).get('entry_point')}
    if BENCH == 'tp':
        rec['micro'] = det.get('micro')
        rec['failed_constraints'] = det.get('failed')
        rec['cs_micro'] = det.get('cs_micro')
        rec['hard_micro'] = det.get('hard_micro')
        rec['delivered'] = det.get('delivered')
        rec['score'] = round(float(det.get('micro') or 0.0), 4)
    if BENCH == 'foqa':
        rec['strict'] = det.get('strict')
        rec['missing'] = det.get('missing')
    logged = p < 0.3 if BENCH == 'hotpotqa' else not det.get('strict') if BENCH == 'foqa' else p < 1
    rec['gold_log'] = gold_log(iid, det, rec['entry']) if logged else None
    return rec

def summ(recs):
    walls = sorted((r['wall'] or 0 for r in recs))
    return {'pass': sum((r['pass'] for r in recs)), 'score': round(sum((r.get('score', r['pass']) for r in recs)), 3), 'n': len(recs), 'calls': sum((r['calls'] for r in recs)), 'tok_in': sum((r['in'] for r in recs)), 'gpu_s': round(sum((r.get('gpu_s') or 0 for r in recs)), 3), 'gpu_s_per_item': round(sum((r.get('gpu_s') or 0 for r in recs)) / len(recs), 4), 'calls_per_item': round(sum((r['calls'] for r in recs)) / len(recs), 3), 'tier_calls': {t: sum(((r.get('tiers') or {}).get(t, 0) for r in recs)) for t in TI.TIERS}, 'tok_out': sum((r['out'] for r in recs)), 'tokens': sum((r['in'] + r['out'] for r in recs)), 'mean_wall': round(sum(walls) / len(walls), 2), 'p90_wall': round(walls[min(len(walls) - 1, int(math.ceil(0.9 * len(walls))) - 1)], 2), 'pjct_per_item': round(sum((r.get('pjct') or 0 for r in recs)) / len(recs), 3), 'errors': sum((1 for r in recs if r['status'] != 'completed'))}

def run_round(d, state):
    """runs every offline item with the given state into dir d"""
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ, THINK_BUDGET='0')
    if os.environ.get('SYMBIOSYS_NOSCEN'):
        env['AFLOW_SCENARIO_PROMPT'] = ''
    script = f'{V2}/run_case.sh'
    json.dump(state, open(f'{d}/state.json', 'w'), indent=1)
    env['SYMBIOSYS_STATE'] = f'{d}/state.json'
    t0 = time.time()
    with ThreadPoolExecutor(CONC) as ex:
        recs = list(ex.map(lambda i: run_case(script, i, f'{d}/{i.replace('/', '_')}.json', env), ITEMS))
    s = summ(recs)
    s['round_wall_s'] = round(time.time() - t0, 1)
    s['dir'] = d
    json.dump({'summary': s, 'records': recs}, open(f'{d}/round.json', 'w'), indent=1)
    log(os.path.basename(d), json.dumps(s))
    return (s, recs)
SYS_TEACHER = 'You are an expert in LLM agent workflow optimisation. You write precise, general, bench-level prompts and rules.'
FINISH = {}

def teacher(prompt, tag):
    """Teacher model call through the local teacher proxy (symbiosys/teacher_proxy.py). Retries 429/5xx/529/timeouts with exponential backoff (<= ~30 min); every retry is logged;
    a failed call never counts as a round."""
    body = {'model': 'opus', 'messages': [{'role': 'system', 'content': SYS_TEACHER}, {'role': 'user', 'content': prompt}], 'max_tokens': 60000}
    t_start = time.time()
    delay = 15
    attempt = 0
    while True:
        attempt += 1
        try:
            req = urllib.request.Request(TEACHER_URL, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            r = json.loads(urllib.request.urlopen(req, timeout=1500).read())
            txt = r['choices'][0]['message']['content']
            u = r.get('usage', {})
            FINISH['last'] = r['choices'][0].get('finish_reason')
            with open(f'{RUNS}/teacher_calls.jsonl', 'a') as f:
                f.write(json.dumps({'t': time.time(), 'tag': tag, 'attempt': attempt, 'in': u.get('prompt_tokens'), 'out': u.get('completion_tokens'), 'finish': r['choices'][0].get('finish_reason')}) + '\n')
            return txt
        except Exception as e:
            code = getattr(e, 'code', None)
            msg = f'{type(e).__name__} {code or ''} {str(e)[:200]}'
            with open(f'{RUNS}/teacher_retries.jsonl', 'a') as f:
                f.write(json.dumps({'t': time.time(), 'tag': tag, 'attempt': attempt, 'err': msg, 'sleep': delay}) + '\n')
            log('teacher error', tag, msg, f'-> retry in {delay}s')
            if code in (400, 401, 403, 404):
                raise
            if time.time() - t_start > 1800:
                raise RuntimeError(f'teacher unavailable for 30 min ({msg})')
            time.sleep(delay)
            delay = min(delay * 2, 300)
OPT_PROMPT = 'We are optimising the LEARNING STATE of a flow-composing agent on a benchmark of {kind}.\nExecutor model: a mid-size open LLM, temperature 0, no thinking. Optimiser: you. Goal: HIGHEST quality on these tasks first ({signal}),\nthen the LOWEST cost (LLM calls / tokens / latency). The flow must be SUFFICIENT per task, not maximal.\n\nHOW IT RUNS. For every task a composer (one executor LLM call, counted in cost) reads the task, the TEMPLATE and the EXPERIENCE and\nchooses per-task parameters from this FIXED step menu (the executor runs the chosen steps with AFlow\'s official operators):\n{menu}\n\nThe TEMPLATE (JSON) holds, for every step, the prompt you write (an empty prompt makes the step unavailable), or for the steps that use\nAFlow\'s official operator prompts an "enabled" flag (false = unavailable to the composer; you must set it to true to add that step), and\nits default parameter value, plus free-text flow_notes shown to the composer. n_samples > 1 is only possible when ENSEMBLE is enabled.\nAlways output the FULL template (every step, every key); a step you omit falls back to unavailable. The EXPERIENCE is a numbered list of bench-level CONDITIONAL rules\n("If the task has property X, then set parameter Y to Z") that the composer applies on top of the defaults.\n\nVERSIONS tried so far (tree; you are extending version {parent}, chosen as parent):\ntag | parent | pass/{n} | executor calls | tokens | mean wall s/task\n{versions}\n\nPARENT TEMPLATE (version {parent}, JSON):\n{template}\n\nPARENT EXPERIENCE (version {parent}):\n{experience}\n\nPER-TASK HISTORY. One block per task: the task text, its pass/fail history across ALL versions (oldest first), then one line for the\nparent, the best version so far and the 3 most recent versions:\ntag | PASS/FAIL | calls | tokens | wall s | per-task parameters chosen | trajectory summary. For tasks that FAILED in version\n{parent}, the official log entry (the gold / correct solution) follows, as AFlow\'s optimizer would see it.\n{records}\n\nINSTRUCTIONS (do all of them in this round; add AND remove at the same time):\n(a) FAILURES: identify the missing capability per failure class and add it: write or improve step prompts (general, no task-specific\n    content), enable steps by default, or add conditional rules that turn steps on for the task class that needs them.\n(b) SUCCESSES: remove redundancy. Where a task class passed with a cheaper configuration (fewer samples, no review, fewer test loops,\n    fewer tool rounds) or passes in every configuration, lower the defaults or add rules that turn steps off for that class.\n    Do not simply pile up steps: every step you keep on must be justified by the history.\n(c) CONDITIONS must be properties visible in the task text alone (kind of computation, presence of examples, number of public tests,\n    trip length, number of cities, people, constraint types, ...). Never condition on outcomes or on anything the composer cannot see.\n(d) NOISE: the executor is not perfectly deterministic. An isolated flip of one task between versions may be noise. Act on patterns\n    that are consistent across several tasks or several runs; when a removal flipped a task pass->fail, compare the two trajectories.\n(e) NEVER mention case-specific entities (function or variable names, literals, numbers, cities, states, dates, prices, names of\n    places or businesses, gold answers) in prompts or rules. Rules must be general. Every rule MUST end with its supporting tasks in\n    the form [support: T03, T11] (at least 2 distinct tasks; rules with fewer are dropped automatically).\n(f) Keep every prompt under 4000 characters and the experience under 12 rules. The step prompts are the instruction part of\n    AFlow\'s Custom / CustomCodeGenerate operators (the task text is appended after them).\n\nOutput format exactly:\n<analysis>concise analysis: failure classes and the capability added; redundancy found and what was removed; noise judgements</analysis>\n<template>the full new TEMPLATE as one JSON object with exactly the keys {keys}</template>\n<experience>the full new EXPERIENCE: numbered rules only, each ending with [support: ...]</experience>'

def tree_scores():
    tr = json.load(open(f'{RUNS}/tree.json'))
    return {t: (tr['nodes'][t].get('score', tr['nodes'][t]['pass']), tr['nodes'][t]['tokens']) for t in tr['order']}

def fmt_history(nodes, parent):
    """full per-version lines only for the parent, the best version and the 3 most recent versions; older versions appear in the P/F history string and in
    the versions table (keeps the Opus prompt ~flat over 20 rounds)"""
    best = sorted(nodes, key=lambda t: (-tree_scores()[t][0], tree_scores()[t][1]))[0]
    detail = list(dict.fromkeys([parent, best] + nodes[-3:]))
    out = []
    recs = {t: {r['item']: r for r in json.load(open(f'{RUNS}/{t}/round.json'))['records']} for t in nodes}
    for i, iid in enumerate(ITEMS):
        hist = ' '.join((('P' if recs[t][iid]['pass'] else 'F') if BINARY else f'{recs[t][iid].get('score', 0):.2f}' for t in nodes))
        out.append(f'### task T{i + 1:02d}\n{task_text(iid).strip()[:1500]}\nhistory ({' '.join(nodes)}): {hist}')
        for t in nodes:
            if t not in detail:
                continue
            r = recs[t][iid]
            tr = dict(r['traj'])
            tr.pop('fanout_wall_s', None)
            extra = '' if BINARY else f' | score {r.get('score')}'
            if BENCH == 'foqa' and (not r['pass']):
                extra += f' | strict {r.get('strict')} | missing {json.dumps(r.get('missing'))[:200]}'
            if BENCH == 'tp':
                extra = f' | constraints met {r.get('micro')}' + (f' | failed: {','.join(r.get('failed_constraints') or [])}' if not r['pass'] else '')
            out.append(f'  {t} | {('PASS' if r['pass'] else 'FAIL')} | {r['calls']} | {r['in'] + r['out']} | {r['wall']} | {json.dumps(r['params'])} | {json.dumps(tr)}{extra}')
        pr = recs[parent][iid]
        if pr.get('gold_log'):
            out.append(f'  official log for the failure in {parent}:\n' + '\n'.join(('    ' + l for l in str(pr['gold_log']).splitlines()[:60])))
    return '\n'.join(out)

def code_entities():
    names = set()
    if M.family(BENCH) == 'code':
        for i in ITEMS:
            names |= set(re.findall('def\\s+(\\w+)\\s*\\(', task_text(i)))
        names -= {'task_func'}
    return names

def gate(template, exp):
    """leak gate: the offline-item entity list (leak_gate.py) + code-entity gate (def names of the D_off prompts) over prompts and rules;
    code blocks are not allowed in the experience text"""
    prompts = '\n'.join((str(v.get('prompt', '')) for k, v in template.items() if isinstance(v, dict))) + '\n' + str(template.get('flow_notes', ''))
    text = prompts + '\n' + exp
    hits = set(LG.find(GATE_DS, text))
    for n in code_entities():
        if re.search('(?<![\\w])' + re.escape(n) + '(?![\\w])', text):
            hits.add(n)
    if re.search('```|\\bdef\\s+\\w+\\s*\\(|>>>', exp):
        hits.add('<code in experience>')
    return sorted(hits)

def sanitize(template, exp):

    def s(t):
        t = LG.sanitize(GATE_DS, t)
        for n in code_entities():
            t = re.sub('(?<![\\w])' + re.escape(n) + '(?![\\w])', '<Function>', t)
        return t
    T = json.loads(json.dumps(template))
    for k, v in T.items():
        if isinstance(v, dict) and 'prompt' in v:
            v['prompt'] = s(v['prompt'])
    T['flow_notes'] = s(str(T.get('flow_notes', '')))
    return (T, s(exp))

def propose(tree, parent, new_tag):
    nodes = [t for t in tree['order']]
    vers = '\n'.join((f'{t} | {tree['nodes'][t]['parent'] or '-'} | {tree['nodes'][t]['pass']}' + ('' if BINARY else f' (score sum {tree['nodes'][t].get('score')})') + f' | {tree['nodes'][t]['calls']} | {tree['nodes'][t]['tokens']} | {tree['nodes'][t]['mean_wall']}' for t in nodes))
    pstate = json.load(open(f'{RUNS}/{parent}/state.json'))
    keys = ['flow_notes'] + [s['name'] for s in M.steps(BENCH)]
    signal = {'tp': "the official per-item constraint pass rate 'constraints met' (graded, the same signal AFlow's search used); the binary final PASS is logged too and is what the benchmark reports", 'hotpotqa': 'token F1 of the answer vs gold (graded)', 'foqa': 'loose accuracy = fraction of gold sub-answers found (graded); strict = all found'}.get(BENCH, 'pass rate (hidden tests / judge)')
    prompt = OPT_PROMPT.format(kind=M.MENU[M.family(BENCH)]['task_kind'], menu=M.render_menu(BENCH), parent=parent, n=len(ITEMS), versions=vers, signal=signal, template=json.dumps(pstate['template'], indent=1), experience=pstate.get('experience_tagged') or '(empty)', records=fmt_history(nodes, parent), keys=json.dumps(keys))
    logrec = {'tag': new_tag, 'parent': parent, 'prompt_chars': len(prompt), 'attempts': []}
    extra = ''
    T = None
    exp = ''
    for attempt in range(4):
        txt = teacher(prompt + extra, new_tag)
        mt = re.search('<template>(.*?)</template>', txt, re.S)
        me = re.search('<experience>(.*?)</experience>', txt, re.S)
        an = re.search('<analysis>(.*?)</analysis>', txt, re.S)
        a = {'attempt': attempt, 'finish': FINISH.get('last')}
        raw = (mt.group(1) if mt else '').strip()
        raw = re.sub('^```(?:json)?\\s*|\\s*```$', '', raw, flags=re.S)
        try:
            tj = json.loads(raw)
        except Exception as e:
            a['error'] = f'template JSON parse failed: {str(e)[:100]}'
            logrec['attempts'].append(a)
            extra = f'\n\nYOUR PREVIOUS ANSWER WAS REJECTED: the <template> block was not a valid JSON object ({a['error']}). Output the full template as one JSON object.'
            continue
        T, errs = M.validate_template(BENCH, tj)
        if errs:
            a['error'] = f'template invalid: {errs}'
            logrec['attempts'].append(a)
            extra = f'\n\nYOUR PREVIOUS ANSWER WAS REJECTED: the template was invalid ({errs}). Keep exactly the required keys and types.'
            continue
        exp = (me.group(1) if me else '').strip()
        hits = gate(T, exp)
        a['gate_hits'] = hits
        logrec['attempts'].append(a)
        logrec['analysis'] = an.group(1).strip() if an else ''
        if not hits:
            break
        if attempt >= 2:
            T, exp = sanitize(T, exp)
            logrec['sanitised'] = True
            break
        extra = f'\n\nYOUR PREVIOUS ANSWER WAS REJECTED by the leakage gate: it contained task-specific identifiers/entities/code ({', '.join(hits[:30])}). Rewrite the prompts and rules without them.'
    else:
        os.makedirs(f'{RUNS}/{new_tag}', exist_ok=True)
        logrec['failed'] = True
        json.dump(logrec, open(f'{RUNS}/{new_tag}/proposal_failed_{parent}_{int(time.time())}.json', 'w'), indent=1)
        log(f'proposal for {new_tag} from parent {parent} failed after {len(logrec['attempts'])} attempts (format/filter); will re-pick a parent')
        return None
    exp_c, kept, dropped = M.filter_experience(exp)
    logrec['rules_dropped_support'] = dropped
    state = {'template': T, 'experience': exp_c, 'experience_for_composer': exp_c, 'experience_tagged': '\n'.join(kept), 'parent': parent, 'tag': new_tag, 'variant': os.environ.get('SYMBIOSYS_VARIANT_TAG', 'default'), **{}}
    os.makedirs(f'{RUNS}/{new_tag}', exist_ok=True)
    json.dump(logrec, open(f'{RUNS}/{new_tag}/proposal.json', 'w'), indent=1)
    return state

def select_parent(tree, k):
    """AFlow DataUtils.select_round: top `sample` versions by score, softmax(alpha * (score*100 - max)) mixed with uniform (lambda).
    Ties in score are ordered by lower cost (quality, then cost)."""
    alpha, lam, sample = (0.2, 0.3, 4)
    pool = list(tree['order'])
    items = sorted(pool, key=lambda t: (-tree['nodes'][t].get('score', tree['nodes'][t]['pass']), tree['nodes'][t]['tokens']))[:sample]
    sc = [tree['nodes'][t].get('score', tree['nodes'][t]['pass']) / len(ITEMS) * 100 for t in items]
    mx = max(sc)
    w = [math.exp(alpha * (s - mx)) for s in sc]
    z = sum(w)
    p = [lam / len(items) + (1 - lam) * x / z for x in w]
    rng = random.Random(1000 + k)
    pick = rng.choices(items, weights=p, k=1)[0]
    return (pick, dict(zip(items, [round(x, 3) for x in p])))

def best_tag(tree):
    return sorted(tree['order'], key=lambda t: (-tree['nodes'][t].get('score', tree['nodes'][t]['pass']), tree['nodes'][t]['tokens']))[0]

def rescore_round(d):
    """recompute a round's records/summary under the CURRENT scoring semantics (no re-execution; e.g. TP score := constraint micro)"""
    j = json.load(open(f'{d}/round.json'))
    ch = False
    for r in j['records']:
        if BENCH == 'tp' and r.get('micro') is not None and (r.get('score') != round(float(r['micro']), 4)):
            r['score'] = round(float(r['micro']), 4)
            ch = True
    if ch:
        s = summ(j['records'])
        s.update({k: j['summary'][k] for k in ('round_wall_s', 'dir', 'interleaved_with', 'items') if k in j['summary']})
        j['summary'] = s
        json.dump(j, open(f'{d}/round.json', 'w'), indent=1)
    return j['summary']

def learn():
    tf = f'{RUNS}/tree.json'
    tree = json.load(open(tf)) if os.path.exists(tf) else {'order': [], 'nodes': {}}
    for t in tree['order']:
        s = rescore_round(f'{RUNS}/{t}')
        tree['nodes'][t].update({'pass': s['pass'], 'score': s.get('score', s['pass']), 'tokens': s['tokens'], 'calls': s['calls']})
    if tree['order']:
        json.dump(tree, open(tf, 'w'), indent=1)

    def add(tag, parent, s, sel=None):
        tree['nodes'][tag] = {'parent': parent, 'pass': s['pass'], 'score': s.get('score', s['pass']), 'calls': s['calls'], 'tokens': s['tokens'], 'mean_wall': s['mean_wall'], 'p90_wall': s['p90_wall'], 'errors': s['errors'], 'selection': sel, 'gpu_s': s.get('gpu_s'), 'gpu_s_per_item': s.get('gpu_s_per_item'), 'tok_out': s.get('tok_out'), 'tok_in': s.get('tok_in'), 'tier_calls': s.get('tier_calls'), 'pjct_per_item': s.get('pjct_per_item')}
        if tag not in tree['order']:
            tree['order'].append(tag)
        json.dump(tree, open(tf, 'w'), indent=1)
    if 'r0' not in tree['nodes']:
        st = {'template': M.seed_template(BENCH), 'experience': '', 'experience_for_composer': '', 'experience_tagged': '', 'parent': None, 'tag': 'r0', 'variant': os.environ.get('SYMBIOSYS_VARIANT_TAG', 'default')}
        if os.path.exists(f'{RUNS}/r0/round.json'):
            s = json.load(open(f'{RUNS}/r0/round.json'))['summary']
        else:
            s, _ = run_round(f'{RUNS}/r0', st)
        add('r0', None, s)
    for k in range(1, ROUNDS + 1):
        tag = f'r{k}'
        if tag in tree['nodes']:
            continue
        if os.path.exists(f'{RUNS}/{tag}/round.json') and os.path.exists(f'{RUNS}/{tag}/state.json'):
            st = json.load(open(f'{RUNS}/{tag}/state.json'))
            s = json.load(open(f'{RUNS}/{tag}/round.json'))['summary']
            add(tag, st.get('parent'), s)
            continue
        st = None
        for pick in range(3):
            parent, probs = select_parent(tree, k + 100 * pick)
            log(f'round {tag}: parent {parent} (probs {probs})' + (f' [re-pick {pick}]' if pick else ''))
            st = propose(tree, parent, tag)
            if st is not None:
                break
        if st is None:
            log(f'round {tag}: no valid proposal from 3 parents -> round skipped (not counted)')
            tree.setdefault('skipped', []).append(tag)
            json.dump(tree, open(tf, 'w'), indent=1)
            continue
        s, _ = run_round(f'{RUNS}/{tag}', st)
        add(tag, parent, s, {'parent': parent, 'probs': probs})
        b = best_tag(tree)
        log(f'after {tag}: best={b} {tree['nodes'][b]}')
    if os.path.exists(f'{RUNS}/frozen.json'):
        log('already frozen (not re-freezing):', json.load(open(f'{RUNS}/frozen.json'))['frozen'])
        return
    freeze3(tree)

def freeze3(tree=None):
    """FREEZE RULE : among the top-3 in-sample versions (score, then lowest tokens) run each twice more on
    the 20 D_off items under the learning condition and freeze the best MEAN score over the 3 runs (ties -> lowest mean tokens)."""
    tree = tree or json.load(open(f'{RUNS}/tree.json'))
    top = sorted(tree['order'], key=lambda t: (-tree['nodes'][t].get('score', tree['nodes'][t]['pass']), tree['nodes'][t]['tokens']))[:3]
    cands = {}
    for c in top:
        st = json.load(open(f'{RUNS}/{c}/state.json'))
        scores = [tree['nodes'][c].get('score', tree['nodes'][c]['pass'])]
        toks = [tree['nodes'][c]['tokens']]
        passes = [tree['nodes'][c]['pass']]
        for k in (2, 3):
            d = f'{RUNS}/freeze3/{c}/run{k}'
            sm = json.load(open(f'{d}/round.json'))['summary'] if os.path.exists(f'{d}/round.json') else run_round(d, st)[0]
            scores.append(sm.get('score', sm['pass']))
            toks.append(sm['tokens'])
            passes.append(sm['pass'])
        cands[c] = {'scores': scores, 'mean_score': round(sum(scores) / 3, 4), 'passes': passes, 'mean_tokens': round(sum(toks) / 3), 'parent': tree['nodes'][c]['parent']}
        log('freeze3 candidate', c, cands[c])
    b = sorted(cands, key=lambda c: (-cands[c]['mean_score'], cands[c]['mean_tokens']))[0]
    json.dump({'frozen': b, 'node': tree['nodes'][b], 'rule': 'best MEAN score over 3 D_off runs among the top-3 in-sample versions (ties -> lowest mean tokens); runs under the learning condition', 'candidates': cands, 'state': f'{RUNS}/{b}/state.json'}, open(f'{RUNS}/frozen.json', 'w'), indent=1)
    publish_frozen(b)
    log('FROZEN (freeze3)', b, cands[b])

def publish_frozen(b):
    """copy the frozen learning state to $SYMBIOSYS_FROZEN_DIR/<bench>/ (default $SYMBIOSYS_WORK/stage1_frozen); keeps an unsanitised copy if sanitised later"""
    import hashlib, shutil
    d = f'{os.environ.get('SYMBIOSYS_FROZEN_DIR', WORK + '/stage1_frozen')}/{BENCH}'
    os.makedirs(d, exist_ok=True)
    src = f'{RUNS}/{b}/state.json'
    shutil.copy(src, f'{d}/state.json')
    fzj = json.load(open(f'{RUNS}/frozen.json'))
    tier_frozen = fzj.get('tiered') if isinstance(fzj.get('tiered'), dict) else None
    json.dump({'bench': BENCH, 'frozen_round': b, 'source': src, 'runs_dir': RUNS, 'variant': os.environ.get('SYMBIOSYS_VARIANT_TAG', 'default'), 'learning_scenario': 'without' if os.environ.get('SYMBIOSYS_NOSCEN') else 'with', 'freeze_rule': fzj.get('rule'), **({'qstar': tier_frozen.get('qstar'), 'aflow_in_sample_score': tier_frozen.get('aflow_in_sample_score'), 'candidates': tier_frozen.get('candidates'), 'fallback': tier_frozen.get('fallback'), 'stop': tier_frozen.get('stop'), 'step_tiers': {k: v.get('tier') for k, v in json.load(open(src))['template'].items() if isinstance(v, dict) and 'tier' in v}} if tier_frozen else {}), 'state_md5': hashlib.md5(open(src, 'rb').read()).hexdigest(), 'time': time.strftime('%Y-%m-%dT%H:%M:%S')}, open(f'{d}/FROZEN.json', 'w'), indent=1)
if __name__ == '__main__':
    cmd = sys.argv[2]
    if cmd == 'learn':
        learn()
    elif cmd == 'freeze3':
        freeze3()
    elif cmd == 'publish':
        publish_frozen(json.load(open(f'{RUNS}/frozen.json'))['frozen'])
    else:
        raise SystemExit('usage: learn.py <app> learn|freeze3|publish')
