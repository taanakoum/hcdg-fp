# Step 9: combinations, candidates and gates

**Result:** gates G3 and G4 pass on the inner splits. The final model is frozen in `configs/wp10_hcdg.json`. No outer score has been
computed.

## What changed the result

The step 8 model lost to A1rwWF by 92 s. The diagnosis (`results/step-09-diagnosis.json`) put the loss 1,200 to 2,400 s before failure,
where the photos say little about how fast a tool will wear. Given the true past grades, the same dynamics had 444 s of error.

| Change | MAE (s), 90 splits | Log score | Kept |
|---|---:|---:|---|
| Step 8 model | 606 | 3.98 | reference |
| + force as evidence on total life | 388 | 3.71 | yes |
| + tool photo as a second wear reading | 363 | 3.73 | in six of ten folds, chosen on each fold's own data |
| Chosen per fold, with input guards | **367** | **3.71** | final model |

Force says almost nothing about wear, but much about how long the tool will last. Exchanging force between tools 200 times never came
close (best 477 s). The signal lies in the spectral and cross-axis figures. Why is not settled: the line at 267 Hz fits a four-edged tool
and is weak in the three shortest-lived tools, which suggests uneven load on the edges.

## Against WP09 (40 shared inner pairs)

| | Final model | A1rwWF | Elapsed life |
|---|---:|---:|---:|
| MAE of mean (s) | **371** | 526 | 708 |
| MAE in the last 600 s (s) | **148** | 434 | 498 |
| 90% coverage, width (s) | 93%, 2,100 | 95%, 3,773 | - |
| 90% interval score (s) | **2,552** | 3,938 | - |

- Difference to A1rwWF: 155 s, interval 29 to 263, better on 9 of 10 tools. It loses on T9 (582 against 302 s).
- Elapsed life is better on T2, T4, T8 and T9, whose lives are close to average.
- Without T1, T2 and T4 (incomplete clocks): 415 against 556 s.
- 90 um, 130 um and isotonic endpoints: 357, 471 and 392 s; elapsed life 654, 821 and 851 s.

## Robustness (27 views, 40 pairs)

| View | MAE (s) | 90% coverage |
|---|---:|---:|
| Clean | 371 | 93% |
| All photos never recorded | 406 | 90% |
| Force never recorded | 570 | 95% |
| Photos dark and blurred after pass 10 | 446 | 90% |
| Force distorted after pass 10 | 392 | 94% |
| Both distorted | 502 | 94% |
| Nothing recorded at all | 683 | 90% |
| Mean of all views | 413 | |

WP09 reports 654 s on average and 968 s at worst, on its own views. Losing 30 to 70% of the photos changed the error by -18 to -7 s; that is
noise of ten tools, not a benefit.

## Problems found and fixed

- **Dark photos read as a fresh tool**: 2,977 s of error and 54% coverage. Every head now masks inputs outside its training range.
- **One missing photo switched off a whole input** without an error. Fixed with a test.
- Two workers wrote one cache file at the same time. Fixed.
- A number in D-044 came from a script that was not kept; corrected in D-075.

## Limits

- 16 variants were scored on the same ten tools, so the inner scores are optimistic. Only step 10 is a held-out check.
- **Overlooked at the time, added in step 10:** on T10, the longest-lived tool, the 90% interval covers only 41% of the queries.
- One in five dark tool photos passes the guard, and the last 600 s stay poor in that view (462 s).
- Discovery and latent methods brought nothing: ten tools are too few for them, as the simulations show (`CANDIDATES.md`).

## Check against PLAN.md, the task and the handbook

Done: I.7 in its order with a stop where adapters failed; I.8 with a control without augmentation; section 9 with simulation first; I.10
comparators. Changed by the owner: discovery and neural variants run although PLAN.md excluded them (D-043, D-048).
**Next:** step 10, sealed outer forecasts.
