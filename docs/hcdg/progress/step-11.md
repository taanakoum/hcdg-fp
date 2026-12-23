# Step 11: one wear model across datasets

**Result:** gate H1 is **not passed**. Learning from the other datasets makes the intervals sharper in all three datasets, and lowers the error on
Nonastreda and MATWI, but not on NASA; on MATWI one tool is covered only 25% of the time. This is from measured wear, not from sensors.

**Test (D-085):** leave one dataset out, then one of its tools. The model gets 2, 4 or 8 worn-out tools of the new dataset. "Own" uses only those;
"fleet" also learns from the other two datasets; "lives" uses only how long those tools lasted. Errors are shares of the tool's life.

| Dataset (tools), references | Own error | Fleet error | Lives error | Fleet minus own | Interval score, own to fleet | Lowest coverage, fleet | H1 |
|---|---:|---:|---:|---|---|---|---|
| Nonastreda (10), 2 | 0.145 | 0.126 | 0.228 | -0.018 [-0.035, -0.001] | 1.10 to 0.85 | T5 65% | yes |
| Nonastreda (10), 4 | 0.144 | 0.126 | 0.234 | -0.018 [-0.029, -0.006] | 0.94 to 0.79 | T5 54% | yes |
| NASA (11), 2 | 0.296 | 0.295 | 0.704 | -0.001 [-0.027, 0.029] | 2.06 to 1.66 | case 13, 75% | yes |
| NASA (11), 4 | 0.200 | 0.220 | 0.639 | +0.019 [-0.014, 0.058] | 1.24 to 1.15 | case 1, 67% | no, error |
| MATWI (8), 2 | 0.685 | 0.622 | 0.786 | -0.063 [-0.266, 0.155] | 4.74 to 3.63 | set 5, 25% | no, coverage |
| MATWI (8), 4 | 0.626 | 0.575 | 0.748 | -0.051 [-0.235, 0.154] | 3.92 to 2.95 | set 5, 25% | no, coverage |

With 8 references fleet helps less: 0.125 against 0.136, 0.189 against 0.193, and on MATWI it is worse, 0.769 against 0.659.

## What works and what does not

- **The wear model itself carries over.** With one set of rules it beats "lives" on average in all three datasets at 2 and 4 references; on NASA the
  error is a third to less than half.
- **Other datasets mostly add certainty.** The gain is in the interval score, largest with 2 references. A new dataset needs a few worn-out tools of
  its own either way.
- **The effect of cutting conditions does not carry over.** The ablation without depth, feed, speed and material was planned with the model:

| References 2 / 4 | With conditions, fleet error | Without, fleet error | Lowest coverage without |
|---|---|---|---|
| NASA | 0.295 / 0.220 | 0.397 / 0.294 | 58% / 67% |
| MATWI | 0.622 / 0.575 | 0.521 / 0.484 | 75% / 75% |

  NASA needs them, MATWI is better without. MATWI's feed per tooth and speed lie far from NASA's, so effects learned there are extrapolated.
  Without conditions the gate would fail as well, on NASA.
- **MATWI is hard for every model.** Lives differ by a factor of five (set 5 has 3 readings before the limit, set 2 has 17), grades are rounded to
  15 um, and forecasts are 0.3 to 0.6 of a life too long.

**Simulation:** 63 new datasets from known populations, 2 references: coverage 87% (standard error 3) for fleet and 90% for own; error 0.42 against
0.41. So even when the model is true, three source datasets do not lower the error; they narrow the intervals by about 11%.

**Limits**
- Three datasets are very few for learning how datasets differ. 29 test tools in all.
- MATWI's reading noise settles at 1.9% of the limit, just below the lowest value of the grid (2%), so it is cut off there.
- All three datasets had been seen before. The two unseen ones (D-082) have not been downloaded.

## Next

An honest choice for a next version is to let each dataset have its own condition effects and share only the wear law. That idea comes from these
results, so it can only be tested on the two unseen datasets, with the rule fixed first.

## Checks

- Design and gate were committed before scoring (`d702124`). One numerical correction before the scores (D-098): old and new agree to 1e-14.
- 13 tests in `test_step11_fleet.py`; the full suite passed after the correction in the parts it touches.
- Results: `results/step-11-score.json`, `step-11-no-conditions.json`, `step-11-simulation.json`, `step-11-sources.json`.
