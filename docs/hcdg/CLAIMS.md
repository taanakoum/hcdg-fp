# Claims (append-only)

Starting point: handbook section 18. A claim moves to "supported" only with a run, config and commit.

| Claim | Status on 2026-12-22 | Needs |
|---|---|---|
| Stored WP09 results | Reported by the HMM project at `af87d7f`; IT-006 was not accepted by its own reviewer | Step 4 recomputes them from stored forecasts |
| Lag-difference table (I.1) | Reproduced while planning | Step 1 script |
| B is a persistent tool location, probably a cutting edge | Inference | Step 1 scripts; a source or the dataset authors |
| Conditional gamma survival formula | Reported by the handbook | Step 5 test |
| Duplicate evidence leaves the posterior unchanged | Design property | Step 8 test |
| Delayed replay equals a fresh run | Design property | Step 8 test |
| Better wear, calibration or life prediction than the baselines | Hypothesis | Steps 7-10 |
| Synthetic text adds independent information | Not claimed; it is derived from the sensors | Real operator notes |
| Causal effect of load or cutting conditions | Not identified | Controlled experiments |
| Transfer to other datasets | Not tested | Separate study |
| State of the art | Not established | New tools and matched comparisons |

## Updates

| Date | Claim | New status | Evidence |
|---|---|---|---|
| 2026-12-22 | Lag-difference table (I.1) | Supported; all counts and medians match. The printed 8.67% at lag 7 should be 8.60% | `audits/wear_lags.json` |
| 2026-12-22 | B is a persistent tool location | Supported by photos, without labels | `audits/units.json` |
| 2026-12-22 | B is a cutting edge | Still an inference | – |

| Added 2026-12-23, inner validation only | Status |
|---|---|
| Label-free evidence improves the forecast distribution over exposure alone | Supported on inner splits: 0.33 nats, 9 of 10 tools (`step-08-core.json`) |
| Workpiece and chip photos carry wear information that is not a clock | Supported on inner splits by two controls (`step-07-variants.json`) |
| Force improves the forecast | Not supported (`step-07-sources.json`) |
| Alias invariance and equality of delayed and fresh inference | Tested, identical bits |
| Lower overall error than A1rwWF | Not supported: 92 s worse on inner splits |
| Added 2026-12-23 after step 9, inner validation only | Status |
|---|---|
| Force improves the forecast | Changed: supported as evidence on total life (606 to 388 s; 0 of 200 exchanges between tools match it), not as a reading of wear. An association across ten tools, not an effect of load |
| Lower error than A1rwWF | Changed: supported on inner splits, 155 s [29, 263], 9 of 10 tools; worse on T9 (`step-09-final.json`) |
| More robust than A1rwWF to missing sources | Lower mean and worst error over different sets of views; no paired test possible (D-078) |
| Causal discovery finds the cause of fast wear | Not supported: no method passes the simulation screen at this sample size (D-064) |
| Latent states can be recovered from ten tools | Not supported in simulation (D-066) |
| Added 2026-12-23 after step 10, outer tests, sealed at `ce39342` | Status |
|---|---|
| Lower error than A1rwWF | 352 against 503 s, 8 of 10 tools, 95% interval [-318, +6] s: likely, not certain (`step-10-outer.json`) |
| Lower error than elapsed life | Supported: 352 against 701 s, interval [-658, -43] s, 7 of 10 tools |
| 90% intervals are calibrated | Not supported tool by tool: 90% on average, but 100% on eight tools, 80% on T1 and 16% on T10, the longest-lived one |
| Force improves the forecast | Supported: 210 s less error than without it, interval [-369, -50] s |
| Photos improve the forecast | Error: not supported (345 s without them). Intervals: supported, better score on 10 of 10 tools |
| Confirmed on independent tools | Not tested |

### 2026-12-23, after step 12 (inner splits, after the outer test)

| Claim | Status |
|---|---|
| The overconfidence on T10 can be repaired without losing accuracy elsewhere | Not supported: none of seven candidates passes H2 |
| Force acts through a constant wear rate per tool | Not supported: 504 s against 367 s; left-out correlation with the fitted rate 0.04, with log life 0.83 |
| B1 to B4 are four cutting edges | Likely, not confirmed: photos of 7 tools, period of four; the paper is silent |
| The edges of a tool wear at different rates | Not supported: a common rate is preferred; low power for spreads below 0.4 |
| Uneven load at the spindle line goes with shorter life | Exploratory: rank correlation -0.61, p = 0.033, ten tools |

### 2026-12-23, after step 11 (three datasets, measured wear)

| Claim | Status |
|---|---|
| One wear model works across three milling datasets | Partly: beats the reference tools' lives on average at 2 and 4 references everywhere; gate H1 not passed |
| Other datasets improve forecasts for a new one | Intervals: supported on Nonastreda and with 2 references on NASA. Error: supported on Nonastreda only |
| Effects of cutting conditions transfer between datasets | Not supported: they help NASA and harm MATWI |
| Sensor forecasts transfer between datasets | Not tested |

### 2026-12-23, after step 14 (causes where the settings vary)

| Claim | Status |
|---|---|
| Deeper cuts and steel speed up wear in NASA | Supported: planned experiment, exact p = 0.005 and 0.006, 13 tools |
| Feed speeds up wear in NASA | Not supported: p = 0.28 |
| MATWI confirms these effects | Not supported and not refuted: its settings go together, intervals include zero and NASA's effects |
| Effects of the settings learned in NASA help forecasts for MATWI | Exploratory: 13% to 14% less error, intervals include no gain, eight tools |
| Effects of the settings help Nonastreda | Impossible with these data: all its tools have one setting |
| The effect of load on wear carries over to Nonastreda | Not supported: borrowing it raises the error by 84% and 43% |
| Causal discovery finds load as a cause of wear on real readings | Not supported: found in 1 of 18 runs, by a method with low power for this edge |

### 2026-12-23, after step 13 (three modalities, three datasets; tools scored twice)

| Claim | Status |
|---|---|
| The same pipeline runs on all three datasets | Supported: one extraction, one set of features and encoders. NASA has no photos |
| Sensors and photos read wear better than the clock | Exploratory: 12% (Nonastreda), 12% (MATWI), 18% (NASA) less error with eight labelled tools, in round two only; all intervals include no gain |
| Reading weights transfer between machines | Not supported in either direction or round |
| Works on a new dataset without any labelled tool | Refuted here: worse than a constant in all three datasets |
| Sensors improve life forecasts | Nonastreda: 17% and 10% less error, intervals [0.71, 1.00] and [0.76, 1.03]. MATWI: no. NASA: worse. Gate H3c not passed |
| Text adds information to its sources | Not supported with eight labelled tools; 4% to 7% less error with two in Nonastreda and MATWI |
| Mantis force tokens improve on simple force figures | Exploratory: 0% to 10% less error in Nonastreda and MATWI, one of six intervals excludes no gain |

### 2026-12-23, after step 15 (measured bands, trust in readings, synthetic tools)

| Claim | Status |
|---|---|
| Sensors, photos and text improve life forecasts in Nonastreda | Exploratory: 9%, 13% and 20% less error with 2, 4 and 8 reference tools; the last two intervals exclude no gain. Gate N missed (T5's coverage; MATWI) |
| Measuring the worn band reads MATWI wear better than regression on image vectors | Supported on eleven sets not used for design: 22% less error, [1%, 43%], 8 of 11. Ten of them had been scored with another reader |
| The band can be measured without wear labels | Supported within a tool: rank correlation 0.59 to 0.94 in five of six design sets; it fails where the first photos are out of focus. Level needs two numbers per camera |
| Bands learned on one microscope read another one | Refuted here: 48% and 60% more error than learning from one or two tools of the new one |
| Reading wear better improves life forecasts in MATWI | Not supported: the average gain comes from one set of eight |
| Time series and text add to a measured band | Not supported: 5% more error in MATWI, interval includes no change |
| Synthetic tools repair the shortage of tools in Nonastreda | Not supported: 1%, 0% and 5% more error with 2, 4 and 8 real tools; a broken generator does as well |
| Synthetic tools look like real ones | Not supported: a classifier tells an unseen tool from synthetic ones (0.75, chance 0.5) |
| With eight labelled tools life can be read directly from the three modalities | Exploratory, found afterwards: 33% less error than without sensors, [21%, 49%], 9 of 10 tools |

### 2026-12-23, after step 16 (inner splits, after the outer test)

| Claim | Status |
|---|---|
| The code still gives the sealed forecasts | Shown: 512 forecasts, same evidence, curves equal to the stored nine decimals (`step-16-reproduced.json`) |
| A speed of wear for each tool improves wear forecasts | Supported 16 passes ahead: 17.6 against 19.3 um, -1.7 [-3.8, -0.4], half of it from T10; not shown 8 passes ahead (`step-16-ahead.json`) |
| A speed of wear for each tool improves life forecasts | **Not supported on average:** 371 against 370 s with one speed for all, [-78, +82], 4 of 10 tools (`step-16-rates.json`) |
| An individual speed helps on tools with very short or very long lives | Exploratory, seen afterwards: better on the four most extreme tools, worse on the other six |
| Force improves the estimate of current wear | Supported on inner splits, small: 10.0 against 11.1 um, -1.1 [-1.6, -0.5], 9 of 10 tools (`step-16-records.json`) |
| Counting readings as independent makes forecasts falsely certain | Supported: 90% intervals cover 40%, error 573 against 367 s (`step-16-comparators.json`) |
| The model beats a discrete hazard, Kaplan-Meier and a straight line | Supported on inner splits: 367 against 505, 701 and 1,701 s |
| Heavy-tailed errors suit the readings | Not supported: a Gaussian fits slightly better on 10 of 10 tools (`step-16-errors.json`) |
| Warnings mark forecasts that should not be trusted | Not supported: 350 s with a warning, 365 s without |
