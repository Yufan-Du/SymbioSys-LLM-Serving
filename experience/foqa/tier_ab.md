baseline (start state, static, all steps as in the template): pass 8/20, score 13.848, predicted online JCT 13.531 s/task, tier calls {"S": 0, "M": 0, "L": 40}
| step | template tier | tried tier | pass (delta) | score (delta) | tasks flipped | predicted JCT s/task (delta) | step out tok/call | step prompt tok/call | finish=length | cap |
|---|---|---|---|---|---|---|---|---|---|---|
| gather | L | S | 7 (-1) | 13.698 (-0.150) | 3 | 8.99 (-4.5) | 98.1 | 738.2 | 1/20 | 1024 |
| gather | L | M | 7 (-1) | 13.398 (-0.450) | 1 | 8.178 (-5.3) | 16.3 | 738.2 | 0/20 | None |
| answer | L | S | 4 (-4) | 11.404 (-2.444) | 6 | 7.171 (-6.4) | 82.5 | 4068.2 | 0/20 | 8192 |
| answer | L | M | 2 (-6) | 11.735 (-2.113) | 6 | 12.13 (-1.4) | 318.4 | 4436.0 | 0/20 | None |
| FORM L_digest_once | - | {"digest": "L"} | 8 (+0) | 13.512 (-0.336) | 4 | 32.711 (+19.2) | 401.9 | 2012.2 | 0/60 | - |