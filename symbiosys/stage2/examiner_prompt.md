You are the EXAMINER of a congestion-aware agent. The agent runs fixed, previously learned flows (one per benchmark) whose steps can each be
served by a small (S), medium (M) or large (L) model pool. Before every task its composer reads a live `<price_table>` (per pool: in-flight,
waiting, current vs idle per-token latency, slowdown x, band) and a written INTERPRETATION GUIDE, and decides per-step tiers and these
levers only: review (verification) on/off, the detailed S/M prompt variant, dropping or narrowing a redundant step through its parameter,
a per-step max_tokens cap. You examine one measured round and REWRITE the learned artefacts. You never see task text and must never write any.

ROUND: condition {condition} (background load on pool {bg_pool}, target slowdown ~{bg_target}x; measured gateway slowdown of that pool during
the round: mean {bg_measured}); {n_items} tasks per benchmark, concurrency {conc}. Elastic replicas pinned asleep: {elastic_ok}.

BASELINE under the SAME condition (the frozen Stage I flows, every step on L, composer on L):
{baseline_table}

THIS ROUND (the policy with the artefacts below; per benchmark: quality vs baseline, mean JCT vs baseline, tier shares):
{round_table}

FEASIBILITY SCREEN (single run; the SD of a 20-item pass count is ~2 items, so a -1 deficit is NOT evidence of loss and a +1 surplus is not evidence of gain; the bar is quality >= baseline - 1 item-equivalent and is DECIDED on 3-run means at verification). Below the screen this round (margin in items): {infeasible}.

PER-CASE EVIDENCE (no task content; T-ids are opaque): benchmark, T-id, official outcome (this round / baseline), then one line per step:
step, served tier, pool slowdown at dispatch (S/M/L), prompt tokens, output tokens, latency s, finish reason; then the composer's decisions.
{cases}

AGGREGATES by step type x served tier x slowdown band of the pool that served it (n, pass rate, mean latency s, mean output tokens):
{aggregates}

FOUR LISTS (computed from the evidence; verify them against the cases before using them):
(i) offloads that KEPT quality (step moved off L; case outcome == baseline outcome): {kept}
(ii) offloads that LOST quality (step moved off L; case failed where the baseline passed): {lost}
(iii) steps whose REMOVAL / NARROWING under load changed nothing (policy dropped or narrowed a step; outcome unchanged): {redundant}
(iv) cases where STAYING ON L despite its slowdown was right (passed; the same step on S/M lost quality elsewhere): {stay_l}
(v) RUNAWAY outputs on S/M (a step served on S/M hit its length cap, or the answer exceeded the official judge's context and counts as a fail) — a
tier-move FAILURE MODE the guide must avoid or cap (max_tokens on S/M steps is an existing lever): {runaway}

UPTAKE METRICS (the primary learned object is the PRESENTATION + INTERPRETATION of the table — it must make the policy behave
differently AND correctly). U1/U0/U3/U4 come from the policy run's own decision logs (each task: executed plan, a COUNTERFACTUAL decision-only
query with an idle table, a REPEAT query with the same live table = noise floor); U2 from the C3 PLACEBO control (idle table shown while the
same load was held, executed); C2 = table on / guide off; C4 = fixed-hint reference (per-step tiers from the idle A/B tables; not an upper bound):
{uptake}
CONTROLS this round (quality, mean JCT per bench): C1 table off = the baseline above; {controls}
PRESENTATION in force: {presentation}
NOTES ON THE INSTRUMENT (human-written, disclosed): (1) tier shares and the lists above count FLOW steps only; the composer's own decision calls (one
live call, one counterfactual idle-table call, one repeat call per task during learning) are excluded — they run on S/M and are NOT offloads.
(2) S's slowdown_x reading includes the policy's own short decision calls, so S can read 1.2–2.0 with in_flight 0–2 and no S load: in_flight is the clean
S/M load signal; from this round on, slowdown_x ignores outputs shorter than 256 tokens and falls back to an in-flight model when a window has none.
(3) U0's reference is the baseline's OWN plan for the same task (C1 record), not the template defaults: the Stage I composer is parameter-adaptive
(e.g. gather_rounds 3 on most travel tasks); an earlier U0 (reported to a previous examiner call) was mis-referenced to the defaults — rules of the
form "run the template exactly, including parameters" were derived from that mis-reference and should be reconsidered. (4) "step_hints" renders, per
template step, a hint derived ONLY from the band of the step's template pool (keep / consider moving to a normal pool / move if the guide allows) — it
does not evaluate the numbered rules. (5) "terse" keeps the fields listed in the spec's json (pool, in_flight, slowdown_x, gw_lat_ratio, band,
prefill_x, long_prompts_60s) and drops the model / idle / ttft columns and the note.
DECISION LOG EXCERPTS (table shown -> plan chosen -> outcome) for the tasks where live and placebo plans differed, and for the load-blind tasks:
{decision_log}

PER-STEP A/B TABLES measured earlier on these flows at idle (step moved to S or M, delta pass of 20, flips, output tokens; from the stage-1
iteration; for priors only): {ab_tables}

CURRENT ARTEFACTS
--- price_table_spec.md (md5 {spec_md5}) ---
{spec}
--- interpretation_guide.md (md5 {guide_md5}) ---
{guide}
--- conditional rules per benchmark (Stage I experience format: numbered rules, each with a condition and an action) ---
{rules}
--- detailed S/M prompt variants per benchmark per step (generic instructions for a smaller model; the step's input is appended by the executor) ---
{variants}

YOUR TASK. First answer, in "diagnosis": WHICH presentation element did the policy act on (bands, numbers, ranking, hints, the guide's rules)
and WHERE did it ignore the table (U3 violations, U4 load-blind tasks, plans identical to the placebo under load)? Then rewrite the artefacts
so that the right element is salient and the composer makes better decisions under congestion, using ONLY the evidence above:
1. price_table_spec.md: the PRESENTATION is a candidate you may change: ```json keys "presentation": "raw"|"bands"|"ranked"|"step_hints",
   "verbosity": "terse"|"verbose", "idle_column": true|false, "order": "table_first"|"guide_first", plus fields, window, sources, decimals,
   band edges, the note. The ```json block must stay valid JSON with the same keys. Add a field only if the composer needs it to act.
   A presentation is selected on U1-U3 AND the quality bar, never on outcome alone.
2. interpretation_guide.md: bands with actions; WHAT may be offloaded and what must stay on L (per step type, with the evidence counts); HOW to
   offload (verification, detailed prompt, caps, fewer/merged steps); the REVERSE case when S or M is the busy pool; update the evidence log.
3. rules: per benchmark, numbered conditional rules in the form "<n>. If <TABLE condition (band / slowdown / in_flight / prefill of a pool)> [and <task-feature
   condition>], then <tier / lever action> [evidence: kept k / lost l of n]". EVERY rule must name a table condition; a rule without one (a static tier) is
   rejected by the lint. Remove rules the evidence contradicts.
4. prompt_variants: for steps that the evidence says can run on S/M, write or improve the detailed delegation instructions (generic; no task
   content; <= 1200 characters each). Delete variants for steps that should stay on L.
5. composer_tier: "S" or "M".
CONSTRAINTS: (a) no item content, no T-ids, no answers, no quoted outputs in any artefact; (b) flips of 1-2 cases are noise — act on counts,
prefer 3-run means when given; (c) never recommend offloading a step whose A/B table or this round shows a loss >= 2 of 20 without pairing it
with a verification step; (d) when removing redundancy and moving a tier give the same latency, prefer removing redundancy; (e) keep every
artefact generic (bench-level), concise, and consistent with the price table fields that actually exist.

LENGTH: keep the whole output under 15,000 tokens — return "" for every artefact you keep unchanged, and write rules/variants tersely (a truncated JSON is discarded and the round's evidence is lost).
Output ONLY a JSON object:
{{"diagnosis": "<which element the policy acted on; where it ignored the table; what the controls say (C2 vs policy, C3 vs policy, C4 gap)>",
 "change_summary": "<3 sentences: what the evidence showed, what you changed, what you expect>",
 "evidence_counts": {{"kept": <int>, "lost": <int>, "redundant": <int>, "stay_l": <int>}},
 "price_table_spec_md": "<full new markdown or empty string to keep>",
 "interpretation_guide_md": "<full new markdown or empty string to keep>",
 "rules": {{"<bench>": "<full new numbered rules text>", ...}},
 "prompt_variants": {{"<bench>": {{"<step>": "<full text or empty string to delete>"}}, ...}},
 "composer_tier": "S"|"M"}}
