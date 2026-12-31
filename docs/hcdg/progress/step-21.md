# Step 21: B V5, distributions of gains and a mixture of forecasts

**Date:** 26 to 31 December 2026. **Base:** `step-19-b-evidence`. **Branch:** `step-21-b-v5`. No network was trained on real recordings and no GPU was used, so this note has no result about a machine.

**Hypothesis (V5-H1):** a network that has learned the distribution of the benefit of a new observation from teachers of other assets forecasts unseen assets better than the same network trained by the task losses only.
**Falsified if** the Holm-adjusted paired test over the five primary tasks does not exclude zero. **Not tested yet:** the campaign needs a GPU and the owner's approval.

## What was built

`wp13_evidence/v5`: a history encoder in continuous time, an evidence graph over single recordings, laws of the gain with their terms of pairs and triples, a domain code from a few labelled assets, four experts whose whole forecast
laws are mixed, a continuous hazard for lifetime, stochastic evidence, imputation by diffusion and by flow matching, and transfer to a new data set, setting or device in eleven ways. Around it: labels from teachers that never saw the
asset, a list of all fits, one farm per GPU, a cost estimate from measurements, scores, tables, explanations, gradient audits, job files, and a [runbook](../../research/b/v5/RUNBOOK-RUCHE.md) for the cluster. V3 is unchanged and is
the control. 78 arms are registered; each one changes one thing.

## What was checked

| Check | Result |
|---|---|
| A forecast without a recording equals a rerun in which it was never made | for all eight views, all histories and the stochastic arm, in double precision |
| Future recordings, labels and clauses change no earlier forecast | tested on every change |
| Every loss reaches the parts that it should and no other; no part is dormant | `v5` on real CWRU recordings with the real Mantis encoder: 4,810 checks, no problem, forecast repeated by a new process (`180890e`). Every other arm: in the rehearsal on the cluster |
| New scorer and tables against the old ones, on 12 sealed forecasts of a fixture | equal to 2e-6; ranks differ where values are tied, on purpose |
| Tiny campaigns from the first fit to the report | six arms in a clean clone of `78bdfd3`: 40 rows finished, 2 without an answer in the data. `v5` alone at `81f9d54`, after the audit: 24 of 24 rows, report written |
| Real recordings through tiny networks | at `180890e`. NASA to CWRU: every row finished, or was refused because the two share no task. CWRU with Mantis: 23 of 30 rows before the time limit, no failure. Both found errors at `78bdfd3`, see below |
| Tests | all suites passed in a clean clone of `78bdfd3`. Since then only module tests of what changed, because the laptop is shared; the complete suites are the first thing that the first job on the cluster runs |

## Found on the way

- **A fit that was cut by the end of a job went on with an old teacher** in the joint step and would have ended with other weights. Every campaign on Ruche would have met this. Fixed, with a test that failed before (B5-037).
- **Maps of low rank never reached DINOv2:** the installed library names its attention maps differently than the selection expected. Fixed for V3 and V5.
- **The comparison of two populations of teachers mixed two families of teachers**, which gave a domain effect where there was none. Fixed.
- **Ties decided ranks:** forecasts that are equal except for the last digits had different ranks. Now a difference below one millionth of the largest value is a tie (B5-030).

## Audit against the plan (30 and 31 December)

Four audits went through the plan demand by demand and looked for the code that does it, as the campaign on the cluster would run it. Of 237 demands (some were counted by two of them) 149 were met, 46 were built smaller than demanded, 35 were missing and 7 depart
with a decision. The tests had shown none of it. All are repaired in code; one waits for a number from the cluster (the depth of `v5-dense-flops`). The heaviest:

- **Teachers had seen the validation assets** of the folds that they labelled, so the choice of epochs and settings was not blind (B5-043).
- **The controls that see only clocks or only metadata** were closed in the history alone. Graph, experts, router and domain code still read the recordings.
- **Laws of the gain, the integral of the hazard and the weights of the experts ran in bf16**, which the plan forbids for them.
- **Bearing faults had left the main test**, and tables averaged over data sets.
- **Losses:** equal use of the experts was asked per asset instead of per update; one arm had no diversity term, another paid its divergence twice.
- Real recordings had already shown what synthetic ones hide: NASA counts minutes, CWRU publishes no settings, and NASA and CWRU share no task (B5-038 to B5-042).

## Open

- Everything on a GPU: precision, memory, speed, and all campaigns. The job files wait for the owner.
- The text encoder learns in the three native arms (B5-058). It was never run on this laptop: the tests use a small double with its interface, and the test with the real one runs in the first job on the cluster.
- Onset of faults has no annotation, and no cohort is untouched. All later results are exploratory for the ten Nonastreda tools.
