baseline (start state, static, all steps as in the template): pass 17/20, predicted online JCT 12.274 s/task, tier calls {"S": 0, "M": 0, "L": 23}
| step | template tier | tried tier | pass (delta) | score (delta) | tasks flipped | predicted JCT s/task (delta) | step out tok/call | step prompt tok/call | finish=length | cap |
|---|---|---|---|---|---|---|---|---|---|---|
| generate | L | S | 17 (+0) | 17.0 (+0.000) | 0 | 5.848 (-6.4) | 353.1 | 444.6 | 0/20 | 8192 |
| generate | L | M | 16 (-1) | 16.0 (-1.000) | 1 | 7.007 (-5.3) | 406.5 | 444.6 | 0/20 | None |
| test | L | S | 17 (+0) | 17.0 (+0.000) | 0 | 11.533 (-0.7) | 1331.2 | 971.2 | 0/4 | 8192 |
| test | L | M | 16 (-1) | 16.0 (-1.000) | 1 | 11.387 (-0.9) | 547.5 | 879.8 | 0/4 | None |
| FORM M_generate | - | {"generate": "M"} | 16 (-1) | 16.0 (-1.000) | 1 | 6.929 (-5.3) | 511.2 | 523.0 | 0/24 | - |
| FORM S_generate | - | {"generate": "S"} | 17 (+0) | 17.0 (+0.000) | 0 | 5.542 (-6.7) | 471.8 | 531.0 | 0/25 | - |