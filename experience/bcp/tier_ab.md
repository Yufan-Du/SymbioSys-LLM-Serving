baseline (start state, static, all steps as in the template): pass 8/20, predicted online JCT 55.924 s/task, tier calls {"S": 0, "M": 0, "L": 80}
| step | template tier | tried tier | pass (delta) | score (delta) | tasks flipped | predicted JCT s/task (delta) | step out tok/call | step prompt tok/call | finish=length | cap |
|---|---|---|---|---|---|---|---|---|---|---|
| gather | L | S | 6 (-2) | 6.0 (-2.000) | 2 | 17.103 (-38.8) | 72.1 | 8780.1 | 0/60 | 1024 |
| gather | L | M | 6 (-2) | 6.0 (-2.000) | 4 | 157.431 (+101.5) | 74.3 | 8969.8 | 0/60 | None |
| answer | L | S | 8 (+0) | 8.0 (+0.000) | 2 | 168.604 (+112.7) | 6975.6 | 26896.8 | 4/20 | 65536 |
| answer | L | M | 8 (+0) | 8.0 (+0.000) | 2 | 94.662 (+38.7) | 1302.3 | 26522.2 | 0/20 | None |
| FORM L_digest_once | - | {"digest": "L"} | 8 (+0) | 8.0 (+0.000) | 0 | 61.95 (+6.0) | 464.1 | 11125.1 | 0/100 | - |