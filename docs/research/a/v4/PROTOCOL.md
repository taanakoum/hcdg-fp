# V4 protocol

Written on 27 December 2026, before any V4 forecast of a real tool was made or scored. Later changes are appended with a date and a reason; nothing is
rewritten. Specification: `Project14_A_V4_Neural_Generative_Degradation_Dynamics.md`, parts I to III. The rules of [V3.1](../PROTOCOL.md) hold where nothing else stands here.

## What is asked

**Main question.** At the same present wear and exposure, does what was recorded before the inspection improve the joint forecast of the wear changes over the
next 200, 400 and 800 s on a tool that was never seen? **Second question.** Does a gain there reach the remaining life?

**Main arm:** `a43`, neural intensity with stochastic jumps. Registered in `configs/research/a/v4/full.yaml` before any score. It is never replaced by an arm
that turns out better; such an arm is reported as what it is.

## Data and their limits

Ten Nonastreda tools that have been scored many times. The campaign uses one registered inner pair of fold and tool per tool from `data/folds.json`: eight other tools train, the outer tool of the fold stays
sealed. Which pair is fixed by the folds (`run.one_per_tool`), never by a result. The main arm is also forecast on the other 30 registered pairs with seed 17, because the earlier models were scored on all 40.
Two arms are compared on the pairs that both were asked for, paired by fold and query, averaged within a tool first.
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

All controls of these hypotheses belong to the campaign (waves 1 to 4). Only the second and third seed of the single changes are optional (wave 5). A page that is written earlier judges a hypothesis by the controls that
ran and names the others.

Every arm of `arms.yaml` changes one thing against the arm it names. All of them are reported, also when they lose or fail.

## Null controls

| Control | Must show |
|---|---|
| made-up tools whose past has no effect (`recovery`, world `null`; wave 4) | no gain from the past; otherwise H1 is not believed on real tools. Until it has run, the report says that this control is open |
| made-up tools whose past has an effect (wave 4) | a gain; otherwise a missing gain on real tools says nothing |
| `shuffled_rate` | the loss of a gain that was real |
| gradient audit of every fitted arm, readers of the end-to-end route and rivals among them | every part that is meant to learn gets a finite gradient that is not zero, frozen parts do not move, a gradient broken on purpose is found |
| made-up tools with rare jumps, noise spikes, standstills, fast smooth wear and no jumps (`sudden`, wave 4) | at most 5% false jumps, at least half of the true ones found, 90% intervals that hold 80 to 97% of the truth. Unless all three hold, jumps are not shown as events on real tools |

Whether the hidden numbers themselves are found is reported apart from whether the forecast is right.

## Choice of settings

Numbers of epochs come from two training tools left out of everything (`monitor: 2`), by the path score, in a round of its own; then the arm is fitted again on all eight. The tool that
is forecast takes no part. Loss weights, widths, learning rates and caps are those of the specification and are not tuned. Seeds 17, 43 and 101 for the main arm, A4.1, A4.2, `a43_continuous` and the
matched control; seed 17 for the other arms, their other seeds at the head of the optional wave 5. The order of the jobs was fixed before any score.

## Statistics

Queries are averaged within a tool, then seeds, then tools. A forecast that failed or is missing leaves the average of its tool undefined, and so the comparison; what the answered queries say stands beside it and is not a result. Intervals resample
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

## Additions before the first run

| Date | What | Why |
|---|---|---|
| 30 December 2026 | Four waves instead of two tiers. Waves 1 to 3 hold the main question and what II.7 and III.2 were read to require, on real tools only (an audit found on 31 December that this reading was too narrow, next line). Wave 4, with made-up tools and all further arms, seeds and pairs, is optional and has a command of its own | the owner asked for fewer runs and for evidence from real tools. No row had run and no score existed |
| 31 December 2026 | Five waves. The comparisons that II.2 to II.6 name and the made-up tools move from the optional wave into the campaign as wave 4; wave 5 holds the rest and starts with the other two seeds | an audit against the wording of the plan: the campaign answered II.7 and left out 13 comparisons of II.2 to II.6. No row had run and no score existed |
| 31 December 2026 | The crossing term of the long step has weight one, not 100 | II.6 asks for the plain sum of energy distance and squared difference |
| 31 December 2026 | Training as the plan words it: eight landmarks per tool, reference sizes from eight batches, 32 to 128 paths in the bound, steps of at most 0.05 ks in the event term, a warm-up of the latent process in the proposal stage, no stage that ends before its warm-up | two auditors who had not built the code read all 2,248 lines of the plan and compared them with what the campaign builds ([verdicts](../plan/demands.csv), [departures](../plan/departures.csv)) |
| 31 December 2026 | The usual change (baseline of the residual changes) is fitted without the tool that is judged; similar age, within 1 ks, is asked of the pairs that are ranked | the same audits; sections 3.1 and 1.6 of the inherited instructions |
| 31 December 2026 | V3.1 trains and uses its learned proposal. Its question, with and without rate evidence, runs beside V4 in waves 1 and 2, the eight feed masks and the exchange of rate readings in wave 3 | the same audits. An exchange `between` tools at the same wear and age that costs as little as one `within` the tool would refute a rate signal that belongs to the tool |
| 31 December 2026 | Every circumstance of the main arm for `no_rate_evidence` too; the same masks, outages, delays and copied clocks for V3.1; `a43_continuous` with all three seeds, since it is one of the laws; three arms that take away one part (`no_branches`, `no_ssl`, `no_lasting_error`) | III.2: identical masks between comparisons; III.1: a control for the removal of each part |
| 31 December 2026 | Report: coverage of the present wear by the filter, learned against plain proposal on one fitted model, smooth survival against quadrature, queries weighted by their chance of a later reading, share of outputs at a bound, regimes in the order of their rates | II.3, II.5, II.6, II.7 |
| 31 December 2026 | **The controls without rate evidence get none.** `no_rate_evidence` and `level_only` of V3.1 read the wear levels alone: predicted changes, their spread, the description of a recording and its quality (blur, saturation, clipping, missing samples) are zero before the history sees them, in training and in forecasts | the second and third look of the auditors: only the likelihood was masked, and the history still carried the rate evidence into the control of H1. A missing gain could not have been read |
| 31 December 2026 | The density of the readings enters the objective as the score of the complete sequence, no longer per release group | section 4.2 of the inherited instructions; the fixed divisor keeps long histories from drowning the other terms |
| 31 December 2026 | A recording that a pretext hides also hides its quality (blur, saturation, clipping, missing samples) | line 1416 of the inherited plan: every descriptor derived from the hidden samples is suppressed |
| 31 December 2026 | In a cross-tool episode the support adapter reads the support tools of that episode and no other | II.6, `L_transfer` |
| 1 January 2027 | Nothing about models, data, scores or the order of the lists. Several small kernels are computed as one; places on a card that wave 1 leaves empty take rows of waves 2 to 4 | training spent its time starting kernels. The numbers are those of before to 12 digits (six arms, all stages, double precision); no row had run |
| 30 December 2026 | A failed or missing forecast leaves an average undefined | an external audit: averages over the answered queries reward an arm that fails on hard ones |
| 30 December 2026 | Demands for the study of sudden wear, in the table of null controls | II.4 asks for false jump rates and coverage; a demand has to stand before the result |
| 30 December 2026 | The solver study repeats every step comparison with four sets of random numbers | II.3 |
