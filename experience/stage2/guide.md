# Interpretation guide (class-based; no pool names, no congestion-state enumeration; CONDITIONAL moves; principle 2 by step family; information lever = structure, never content)
Nothing here names a benchmark, a pool, or a combination of pool states. The table has one row per tier class;
classes are named by capability size (largest, mid, small; a "_slow" suffix marks a slower replica of the same class). Only the table changes
from task to task; this text does not.

## Principle
- The table changes ONLY tiers, max_tokens caps, the extra-information field and the verification lever. Parameters that shape the work itself
  (gather_rounds, max_queries, read_docs, decompose, test_loops, n_samples) are the SAME as you would choose with an idle table, task by task.
- Never narrow, drop or add a work step because of load. Verification (review on / a test pass) may be ADDED as the price of a move; never removed.
- CAP RULE: you may set "<step>_max_tokens" ONLY on a step that you MOVE to a smaller class (the cap_advice_moved_only column is for those steps).
  Never set a cap on a step that stays on its template class — the runtime ignores such a cap and keeps the template cap (a cap on an
  unmoved long-output step truncates its answer and loses quality for nothing). A cap never raises a template cap. Copy caps as integers.

## Reading the table
- rel_price = live slowdown × idle reference (seconds per output token relative to the largest class at idle). Lower is cheaper right now.
- Decode time ≈ output tokens × rel_price. Long outputs dominate: on a class at 6× idle, digests take 29-74 s and runaway answers 39-565 s.
  Steps under 400 output tokens cost 1-10 s anywhere.
- headroom = how much more work the class can take before slowing (high / some / none). in_flight is the clean load signal: trust it first;
  a class with in_flight <= 2 is effectively idle even if its slowdown reads up to 2.0.
- prefill is paid by the receiving class; the mid class prefills slowest (~10k tokens ≈ 5 s). Never send a > 8k-token prompt to a class whose
  row shows long_prompts_60s > 0 or prefill_x > 0.5.
- cap_advice_moved_only is the cap the row suggests for a long-output step that you MOVE to that class; it never applies to unmoved steps.

## PRINCIPLES (how to adapt the flow to the prices)
0. AT NORMAL LOAD KEEP THE TEMPLATE PLACEMENT (quality first). The template tiers are the best-quality plan; a smaller class is almost always
   "cheaper" on paper, and that alone is NEVER a reason to move. The largest class counts as CONGESTED only when its row shows
   rel_price >= 6.00. Nothing else counts: headroom, in_flight and waiting of the largest class are NOT congestion signals here (the largest
   class reads headroom = none and rel_price 1-5 under the ordinary arrival load of this deployment; only rel_price separates ordinary load
   from real congestion). If rel_price < 6.00, do not move any step, even if a smaller class is cheaper and the step is Capable there; keep
   every tier as in the template and set no caps.
1. ONLY WHEN THE LARGEST CLASS IS CONGESTED (rule 0): move a Capable step (capability column ok, or ok_with_check with a check in the plan) to a
   smaller class that has headroom, preferring the ADJACENT class (largest -> mid). Graded by rel_price of the largest class: 6.00-10.00 ->
   move only the SHORT Capable steps (under ~400 output tokens: decompose, gather, plan, review, test); above 10.00 -> move all Capable steps.
2. Whenever you move a step to a smaller class you MUST accompany the move, and the accompaniment is FIXED by the step family:
   - ANSWER and CODE-GENERATION steps (answer, ensemble, generate): you MUST add a verification step on a larger class — set "review": true with
     "review_tier" = the step's template class or larger (for code: test_loops >= 1). "More information" alone is NOT acceptable for these steps;
     an answer/generate step moved to a smaller class without verification is reverted by the runtime to its template class.
   - DECOMPOSE / PLAN / GATHER steps: give the smaller model more information — fill "<step>_info" with explicit sub-goals, the constraints the
     output must satisfy, and the output format (2 to 6 concrete lines; prepended to the step's prompt). Verification is also acceptable.
   - SUMMARY / DIGEST steps with long outputs: do NOT move them to the smallest class; if you move them to the mid class, set a cap (cap_advice).
   If you cannot afford the accompaniment (e.g. the flow has no review step), do NOT move the step.
   WHAT "<step>_info" MAY CONTAIN: the question's type and structure (bridge / comparison / yes-no, number of hops), sub-goals phrased with the
   question's OWN entities, the output format and constraints (span vs year vs name; "copy a contiguous span"; "one item per line"). WHAT IT MAY
   NOT CONTAIN: facts taken from the context, candidate or final answers, or any name, number or quoted span that does not appear in the question
   itself. The runtime strips such content; an answer or code-generation step whose info carried it is kept on its template class. The smaller model
   must do the step's work itself — the information lever transfers the task structure, never the solution.
3. Never move a step whose capability reads "no" for the destination class. A "no" move is reverted by the runtime to the template step.
4. Prefer the ADJACENT smaller class (largest -> mid before largest -> small). Move to the small class only when the mid class has no headroom.
5. A "_slow" class is the same model behind a slower replica: it is a destination only when the base class of the same size has no headroom.
6. The reverse case: a step planned on a class whose row shows no headroom and rel_price >= 1.5 goes back to its template class when the
   template class has headroom. When every class is slowed, keep the template tiers and apply only the caps.
7. Everything is relative: decide from the largest class's own row (rule 0) and the ORDER of rel_price / headroom of the others, never from a
   remembered state of the system. State in "load_band_used" whether the largest class is congested (rule 0) and which fields showed it.

## Decision-step hygiene
- Output a short plan (< 400 tokens): tiers, caps, "<step>_info" texts and parameters.
- In "load_band_used" state which class rows you compared and, for every move, which accompaniment (verification or information) it carries under principle 2.
