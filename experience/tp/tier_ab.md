baseline (start state, static, all steps as in the template): pass 12/20, score 17.744, predicted online JCT 85.66 s/task, tier calls {"S": 0, "M": 0, "L": 100}
| step | template tier | tried tier | pass (delta) | score (delta) | tasks flipped | predicted JCT s/task (delta) | step out tok/call | step prompt tok/call | finish=length | cap |
|---|---|---|---|---|---|---|---|---|---|---|
| gather | L | S | 7 (-5) | 16.356 (-1.388) | 11 | 77.2 (-8.5) | 98.8 | 1342.3 | 0/40 | 1024 |
| gather | L | M | 9 (-3) | 14.989 (-2.755) | 7 | 55.713 (-29.9) | 133.7 | 1420.3 | 0/40 | None |
| digest | L | S | 11 (-1) | 16.628 (-1.116) | 3 | 98.226 (+12.6) | 4787.1 | 6713.1 | 0/20 | 21102 |
| digest | L | M | 13 (+1) | 17.039 (-0.705) | 7 | 372.703 (+287.0) | 4753.6 | 6506.3 | 0/20 | None |
| plan | L | S | 12 (+0) | 17.467 (-0.277) | 4 | 77.45 (-8.2) | 408.8 | 9852.8 | 0/20 | 8192 |
| plan | L | M | 13 (+1) | 17.978 (+0.234) | 3 | 84.281 (-1.4) | 413.9 | 10122.5 | 0/20 | None |
| review | L | S | 2 (-10) | 12.611 (-5.133) | 10 | 74.589 (-11.1) | 657.1 | 10306.4 | 0/20 | 8192 |
| review | L | M | 12 (+0) | 18.089 (+0.345) | 4 | 83.081 (-2.6) | 473.4 | 10264.6 | 0/20 | None |
| FORM L_digest_once_no_review | - | {"digest": "L", "review": null} | 3 (-9) | 15.722 (-2.022) | 9 | 64.031 (-21.6) | 818.3 | 4709.6 | 0/80 | - |
| FORM L_digest_once | - | {"digest": "L"} | 5 (-7) | 16.284 (-1.460) | 9 | 83.666 (-2.0) | 875.0 | 5825.0 | 0/100 | - |