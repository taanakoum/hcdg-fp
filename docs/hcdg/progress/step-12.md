# Step 12: overconfidence, force in the wear rate, and four cutting edges

**This step was started after the outer test** (D-087). Everything here uses inner splits. No outer score was computed. The sealed forecasts and
`configs/wp10_hcdg.json` are unchanged.

**Result:** no candidate passes gate H2, so the frozen model stays. Force does not work through a constant wear rate. B is probably the cutting
edge, but uneven wear rates between edges are not supported.

## 1. Overconfidence

Gate H2 (D-088): every tool at least 60% coverage, at most 10 s more error and 0.05 more log score than the frozen model.

| Model | Error (s) | Log score | Lowest coverage | T9 error (s) | T10 error (s) | T10 coverage | H2 |
|---|---:|---:|---|---:|---:|---:|---|
| Frozen | 367 | 3.71 | T10 41% | 558 | 963 | 41% | fails on coverage |
| F4: flat part only | 374 | 3.73 | T10 47% | 546 | 940 | 47% | fails on coverage |
| F3: leverage relative to the calibration | 405 | 3.81 | T10 14% | 660 | 1,018 | 14% | fails |
| F5: F3 and flat part | 396 | 3.80 | T10 31% | 622 | 990 | 31% | fails |
| F1: leverage added | 445 | 3.86 | T10 80% | 423 | 898 | 80% | fails on error |
| F2: F1 and flat part | 457 | 3.87 | T10 82% | 422 | 884 | 82% | fails on error |
| R1: force in the wear rate | 504 | 3.96 | T5 80% | 447 | 897 | 96% | fails on error |
| R2: R1 with leverage and flat part | 535 | 3.97 | T5 74% | 433 | 888 | 97% | fails on error |
| No force | 566 | 3.99 | T5 75% | 430 | 885 | 98% | reference |

- F1, F2, R1 and R2 were round one. F3, F4 and F5 were added after seeing it (D-096), so they are weaker evidence.
- **F1 was specified wrongly.** The calibrated variance comes from left-out tools and already contains the average leverage. F1 counted it twice
  (D-095).
- **Leverage cannot find T10.** Its leverage is 143, the calibration tools average 168. Its force looks ordinary; its life does not.
- **What remains is a trade.** Whatever weakens force enough to cover T10 costs the other tools more than it saves. Without Fz the picture is the
  same (F4: 365 s, T10 39%).

## 2. Force in the wear rate

R1 lowers the error of T9 from 558 to 447 s and of T10 from 963 to 897 s, but the average rises by 137 s [51, 215]. Most of the gain on T9 and T10
comes from trusting force less: without any force they are at 430 and 885 s.

The reason is in `results/step-12-diagnosis.json`. The same ridge, on left-out tools, predicts log total life with a correlation of 0.83 and the
fitted log wear rate with 0.04. Life and rate correlate at -0.85, but force follows the part of life that one constant rate per tool does not
express, for example an early steep rise. With ten tools this is an observation, not a proof.

## 3. Four cutting edges

| Test (D-091) | Outcome | Holds |
|---|---|---|
| E1 wear-band corner in every B photo | Clear for 7 tools, undecided for T1, T2, T6; judged by one reader | 7 of 10 |
| E2 fourth harmonic largest of 1 to 7 in Fx, Fy | Largest in 2 tools (T2, T6). In all ten, harmonics 1 and 4 hold over 98% of the power | no |
| E3 edge rates predict later wear better | Never selected; an edge spread of 0.2 lowers the log evidence by 5.7 | no |
| E4 load index follows the spread of edge rates | Correlation 0.61, p = 0.032 | yes |
| E5 load index goes with a shorter life | Correlation -0.61, p = 0.033 | supporting only |

- Force is therefore **not** tied to edge rates; the rule needed E3 and E4.
- E3 is a weak test: with true edge spreads of 0.2 and 0.4 it would hold in 12% and 50% of simulated datasets (8 each). The evidence curve says more:
  it favours a spread below about 0.1. Allowing reading noise below 3 um changes neither (`results/step-12-low-noise.json`).
- E4 weakens to 0.44 once life is held constant (rank partial correlation, not tested). Short-lived tools have fewer photos and thus noisier edge
  rates, which alone could produce part of E4.
- Harmonics 1 and 4 without 2, 3 and 5 fit a cutter with four edges that runs off centre. That reading was made after seeing the data.

**First edge to reach the limit** (D-092, a different task from the registered one, with measured wear): 727 s of error and 66% coverage; elapsed
life 902 s. Edge rates were never selected, so both models give the same forecasts. The first edge reaches 110 um up to 987 s before the registered
endpoint (T5). In T2 and T9 it comes slightly later, because its curve is isotonic and the registered one a power law.

## Next

1. The dataset authors can settle what B means: [draft question](../question-to-authors.md).
2. T10 cannot be repaired from ten tools of one type without losing elsewhere. More tools, or the other datasets of step 11, are needed.
3. More rounds on these inner splits would only fit them; D-096 set round two as the last.

## Checks

- Code and rules were committed before each score: `a3f379f` (round one), `2f61918` (edges), `048fa17` (round two).
- The frozen path reproduces the step 9 inner result (367 s, 3.71).
- Tests: `test_step12_force_rate.py`, `test_step12_edges.py`.
- Step 11 was paused for this step and continues on this branch.
