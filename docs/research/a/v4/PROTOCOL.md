# V4 protocol

Written on 27 December 2026, before any V4 forecast of a real tool was made or scored. Later changes are appended with a date and a reason; nothing is
rewritten. Specification: `Project14_A_V4_Neural_Generative_Degradation_Dynamics.md`, parts I to III. The rules of [V3.1](../PROTOCOL.md) hold where nothing else stands here.

## What is asked

**Main question.** At the same present wear and exposure, does what was recorded before the inspection improve the joint forecast of the wear changes over the
next 200, 400 and 800 s on a tool that was never seen? **Second question.** Does a gain there reach the remaining life?

**Main arm:** `a43`, neural intensity with stochastic jumps. Registered in `configs/research/a/v4/full.yaml` before any score. It is never replaced by an arm
that turns out better; such an arm is reported as what it is.

## Data and their limits

Ten Nonastreda tools that have been scored many times. The original development protocol forecast each once. Before Ruche execution the campaign was expanded to the 40 registered inner fold/tool pairs in data/folds.json. Each fit uses eight other tools and seals the outer test tool. Repeated predictions are paired by fold and query and aggregated within tool before inference. The 90-pair inner protocol is available for historical reconstructions.
Everything found here is exploratory, whatever its p-value. Only new tools can confirm it. T10 is shown on its own and with every main result without it; nothing is chosen on it.

The number of queries with support is counted again from the times of the readings (tolerance: the smaller of a fifth of the horizon and 75 s) and
printed at the top of the report.

## Hypotheses

Improvement is control minus candidate in a score that is better when lower. Each hypothesis names its control, its main score and what would refute it.

| | Hypothesis | Control | Main score | It fails if |
|---|---|---|---|---|
| H1 | The recorded history improves the path forecast at equal present wear | `no_rate_evidence`, matched wear | energy score, `matched` | the interval over tools includes 0, or the gain is gone with 0.25 µm strata or without T10 |
| H2 | The learned dynamics improve on V3.1 | `v31` | energy score, `anchored` | the interval includes 0 |
| H3 | A gain in the path reaches the life | `v31` | log score of the life, `natural` | the interval includes 0. A gain in H2 without one here is reported as such |
| H4 | Jumps add something to the continuous law | `a43_continuous` | energy score, `anchored` | the interval includes 0. On real tools a sensitivity analysis: the readings are too sparse to identify jumps |
| H5 | A memory that generates helps | `no_memory`, `steady_memory`; `v32` against `v31` | energy score, `anchored` | the interval includes 0 |
| H6 | The relations between recordings matter, not only their number | `no_graph`, `shuffled_graph` | energy score, `anchored` | either control is as good |
| H7 | The content of a predicted change matters, not its distribution | `shuffled_rate` | energy score, `matched` | the control is as good |
| H8 | The learned proposal changes the effort, not the answer | `baseline_posterior` against `particle_training` | effective sample size and spread of the log normaliser at 256 to 2,048 particles | the converged forecasts differ by more than chance: then there is an error to find |
| H9 | A richer law of the readings helps | `gaussian_observation`, `student_observation`, `flow_observation` | log score of the life and energy score | the interval includes 0 |
| H10 | Gradients from future scores into the encoders help | `end_to_end` against `a43` | energy score, `anchored` | the interval includes 0 |
| H11 | A process that carries wear forward beats direct forecasts | `flow_matching`, `diffusion`, `direct_survival` | energy score; Brier score at 300, 600 and 1,200 s | a rival is better |
| H12 | Calibration of each view helps | `zero_calibration`, `shared_calibration`, `support_adapter` | log score of the life, `natural` | the interval includes 0 |

Every arm of `arms.yaml` changes one thing against the arm it names. All of them are reported, also when they lose or fail.

## Null controls

| Control | Must show |
|---|---|
| made-up tools whose past has no effect (`recovery`, world `null`) | no gain from the past; otherwise H1 is not believed on real tools |
| made-up tools whose past has an effect | a gain; otherwise a missing gain on real tools says nothing |
| `shuffled_rate` | the loss of a gain that was real |
| gradient audit of every arm | every part that is meant to learn gets a finite gradient that is not zero, frozen parts do not move, a gradient broken on purpose is found |

Whether the hidden numbers themselves are found is reported apart from whether the forecast is right.

## Choice of settings

Numbers of epochs come from two training tools left out of everything (`monitor: 2`), by the path score, in a round of its own; then the arm is fitted again on all eight. The tool that
is forecast takes no part. Loss weights, widths, learning rates and caps are those of the specification and are not tuned. Seeds 17, 43 and 101: the main arms and the
matched control get all three, the others 17 first and the rest in the second tier. The order of the jobs was fixed before any score.

## Statistics

Queries are averaged within a tool, then seeds, then tools. Two arms are compared on the queries that both answered; the others are counted and named. Intervals resample
tools (95%). Sign-flip p-values; Holm's correction within each family for each question. The families stand in `wp12_research/v4/scoring.py` (`QUESTIONS`):
main (five controls), matched (four), laws, and one for each group of `arms.yaml`. Every table shows the tools one by one, the result without the most influential tool and
the result without T10.

The matched comparison uses the same draws of present wear for all arms, from `no_rate_evidence`, in strata of 0.5 µm. Queries where an arm has no particle in a stratum that
has probability are retried with 2, 4 and 8 times the particles, then flagged `no_overlap`, left out of the comparison and counted.

## Numerics

| Check | Accepted if |
|---|---|
| processor against GPU, float64, same random numbers | 1e-7 absolute or 1e-5 relative |
| twice the particles or draws | risk moves by less than 0.01 and the median life by less than 5 s, for 95% of the queries. Not met: the size needed is reported and the claim restricted |
| length of the step 0.1, 0.05, 0.025, 0.0125 ks | difference within Monte Carlo error and below the resolution of a wear reading |
| one learned long step | risk within 0.02 and wear within 1.0 µm beyond chance, at the 95th percentile. Otherwise it is not used |

A tolerance is not raised after a result is seen.

## Which failures count

A row that ends with a numerical error stays failed and is reported with its reason. Settings are not changed to make it pass. A bug is fixed with a test that fails before, under a new commit
and with new job lists; the affected rows run again for every arm that used the code. An arm that loses completes its experiment.
