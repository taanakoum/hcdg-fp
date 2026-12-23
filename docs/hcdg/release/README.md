# HCDG-FP: release package

HCDG-FP forecasts how long a milling tool can still cut before its wear reaches 110 µm, after every pass and with a probability for
every time. It was tested on the ten Nonastreda tools, each forecast by a model trained on the other nine.

## Result

| Outer tests, 357 queries, tools weighted equally | HCDG-FP | A1rwWF (WP09) | Elapsed life |
|---|---:|---:|---:|
| Mean absolute error (s) | **352** | 503 | 701 |
| Error in the last 600 s (s) | **174** | 330 | 493 |
| Bias (s) | -41 | -56 | +44 |
| 90% interval: coverage, width (s) | 90%, 1,945 | 94%, 2,505 | - |
| 90% interval score (s, lower is better) | 2,651 | 2,685 | - |

![Error for each tool](errors_by_tool.png)

- **Against A1rwWF:** 150 s less error, better on 8 of 10 tools. The 95% interval over tools runs from 318 s better to 6 s worse, so ten
  tools do not settle it. The interval score is practically the same.
- **It fails on T10**, the tool that lasted longest (5,312 s; the next lasted 4,522 s). The forecasts are 1,046 s too short on average, and the
  90% interval covers only 16% of the queries. With 1,539 s left, it expected 504 s. The error is on the safe side, but the stated certainty
  is wrong. A1rwWF has a similar error there (918 s) with honest intervals (93%).
- **It loses on T9** (679 against 387 s) **and T10** (1,046 against 918 s). On T2, T4 and T9, whose lives are close to average, simply
  subtracting the time used from the mean life is better than either model.
- **Other baselines:** exposure only 664 s, direct regression with the same data 441 s, constant 982 s, A1rwWF+M3 520 s.
- **Without T1, T2 and T4**, whose clocks are incomplete: 403 against 520 s.
- **Other definitions of failure** (elapsed life in brackets): 90 µm 321 s (647), 130 µm 478 s (817), isotonic curve 353 s (841).

**These tests are not a clean confirmation.** The outer labels had been read four times in the earlier project, and the idea of using
force as evidence on total life came from inner results that together cover all ten tools. Only new tools can confirm the result.

## What the sensors contribute

| Outer tests | Error (s) | 90% interval width (s) |
|---|---:|---:|
| Everything | 352 | 1,945 |
| No force | 562 | 3,384 |
| No photos | 345 | 2,238 |
| Neither (exposure only) | 664 | 4,057 |

**Force brings the accuracy.** It says little about current wear, but a lot about how long a tool will last. **Photos do not lower the
error on these tests.** They narrow the intervals: the interval score is better with photos on all ten tools (by 633 s on average).
The reason force works is not established. The link holds between ten tools and is no proof of a cause.

## Lost, late and corrupted data

![Error by outage](outages.png)

Mean over 27 views 382 s, worst 664 s (nothing recorded). Inputs outside the training range are masked. Known weak spot: with dark, blurred
photos the error in the last 600 s is 368 s, because about one in five dark tool photos still passes the check. WP09 reports 555 s without
images, 585 s without force and 877 s with nothing on its own outer views.

## Calibration

![Calibration](calibration.png)

**The average of 90% hides two opposite faults.** On eight tools the 90% interval covers every query, so it is wider than needed. T1 has 80%
and T10 16%. The model does not notice when a tool lasts longer than any it was trained on; inner tests showed the same for T10 (41%). The
forecast is also too cautious at the early end: where it gives a 30% chance of failure, only 13% have failed. Single tools are in
[per_tool.csv](per_tool.csv).

## Alarms

Share of tools missed (no alarm before failure) and stopped more than 900 s early, for some thresholds:

| Rule | Missed | Too early | Mean warning (s) |
|---|---:|---:|---:|
| Risk of failure within 300 s at least 30% | 0% | 40% | 778 |
| Risk of failure within 300 s at least 50% | 20% | 20% | 651 |
| Mean forecast below 600 s | 0% | 40% | 800 |
| A1rwWF mean below 600 s | 20% | 30% | 831 |
| Elapsed life below 600 s | 30% | 30% | 990 |

No rule is recommended, because the costs of a missed failure and an early change are not known. Full curves are in
[step-10-outer.json](../results/step-10-outer.json).

## Contents

| Item (handbook section 22) | Where |
|---|---|
| Manifest of data, labels, encoders and WP09 | [manifest.json](../../../manifest.json) |
| Environment lock | [requirements.lock](../../../requirements.lock) |
| Configuration and folds | [wp10_hcdg.json](../../../configs/wp10_hcdg.json), [folds.json](../../../data/folds.json) |
| Hashes of all of these and of every result | [hashes.json](hashes.json) |
| Sealed forecasts, with the evidence behind each | [data/predictions/](../../../data/predictions/); sealed in the commit before the one that scores them |
| Scores for each tool | [per_tool.csv](per_tool.csv) |
| Seeds and lost passes of the corrupted views | [corruption.json](corruption.json) |
| Queries not scored: 155 passes at or after the endpoint | [excluded_queries.csv](excluded_queries.csv) |
| Calibration plot | [calibration.png](calibration.png) |
| Grid convergence | [convergence.csv](convergence.csv) |
| Run time and memory | 45 to 75 ms per forecast without the tool photo, 300 to 540 ms with it; 2.6 GB peak per process, laptop CPU, four processes at once |
| Failed ablations and candidates | [CANDIDATES.md](../CANDIDATES.md), [results/](../results/) |

**Reproduce:** `scripts.predict_outer` makes the forecasts (18 minutes; it refuses to run while a seal exists), `scripts.score_outer` scores
them, and `scripts/recompute_outer.py` repeats 572 scores without any project code (largest relative difference 3e-10).

## Acceptance checklist (handbook I.10)

- [x] **Data dictionary.** Clock units, copied recordings and release order are resolved. The meaning of B is not: evidence points to a cutting
  edge, no source confirms it, and claims are limited to that.
- [x] **Only the visible past is used.** Changing future labels, photos or text leaves earlier forecasts identical (tested). The outer run hides
  the test tool's grades and endpoint first; hiding them changes no forecast (tested on an inner split).
- [x] **Known training groups** for every transform and calibrator; controls for tool identity and leakage pass.
- [x] **The filter conserves probability** and agrees with simulation, grid refinement, a log-space reference and full replay.
- [x] **Clean, absent, delayed, recovered, stale and duplicate sources** behave as specified; copies cannot narrow an interval.
- [x] **Comparisons**, with two gaps. Done: exposure-only, block plus exposure, direct regression, A1rwWF. Missing: A1rwW+M3, whose
  forecasts stayed on the cluster (published: 456 s on inner folds 0 to 6 only), and a censoring-aware comparator, because every tool
  reached the limit.
- [x] **Results** include single tools, worst outage, late bias, width and coverage, alarms, computation time and exclusions.
- [x] **Transfer.** Only unseen tools were tested. Unseen conditions, other datasets and few-shot calibration were not. Forecasts from
  measured wear are reported separately (step 6).
- [x] **Kinds of claims** are kept apart in the table below.

## Claims of the handbook (section 18)

| Claim in the handbook | Status there | Status now |
|---|---|---|
| WP09's rate bottleneck and baselines | Historical evidence | Stored forecasts reproduce the published 526 s (inner) and 503 s (outer). The bottleneck is confirmed: with measured past wear our dynamics have 444 s of error, with photos alone 618 s |
| Diagnostics of the raw wear labels | Reproduced | Reproduced; one misprint found (lag 7 is 8.60%, not 8.67%) |
| Exact conditional Gamma survival formula | Derived | Confirmed by simulation and by the reference value 0.467204 |
| Copies change nothing; late data equals a fresh run | Designed, untested | Shown by tests, bit for bit |
| Better accuracy, calibration and remaining life | Hypothesis | Remaining life: 150 s less error than A1rwWF, not certain with ten tools. Calibration: not better. 90% on average, but 16% on T10 and 100% on eight tools. Wear accuracy: not compared with A1rwWF |
| Causal effect of load; discovered graph | Exploratory | Still not identified. No discovery method was reliable at this sample size in simulation |
| Causal transfer to other datasets | Hypothesis | Not tested |
| Independent value of language | Unverified | Unverified: the text is made from the sensors and only stands in when a photo is lost |
| State of the art | Not established | Not established |
| Initial settings and gates | Proposals | Changed only on inner data; every change is in [DECISIONS.md](../DECISIONS.md) |
