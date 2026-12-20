baseline (start state, static, all steps as in the template): pass 17/20, score 18.467, predicted online JCT 13.373 s/task, tier calls {"S": 0, "M": 0, "L": 40}
| step | template tier | tried tier | pass (delta) | score (delta) | tasks flipped | predicted JCT s/task (delta) | step out tok/call | step prompt tok/call | finish=length | cap |
|---|---|---|---|---|---|---|---|---|---|---|
| decompose | L | S | 15 (-2) | 17.267 (-1.200) | 2 | 7.113 (-6.3) | 88.7 | 1472.7 | 0/20 | 1024 |
| decompose | L | M | 17 (+0) | 18.2 (-0.267) | 2 | 8.243 (-5.1) | 110.2 | 1472.7 | 0/20 | None |
| answer | L | S | 17 (+0) | 18.467 (+0.000) | 0 | 7.79 (-5.6) | 5.4 | 1644.3 | 0/20 | 8192 |
| answer | L | M | 17 (+0) | 18.467 (+0.000) | 0 | 8.562 (-4.8) | 5.4 | 1647.1 | 0/20 | None |