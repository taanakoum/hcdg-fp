# Step 21: B V5, distributions of gains and a mixture of forecasts

**Date:** 26 and 27 December 2026. **Base:** `step-19-b-evidence`. **Branch:** `step-21-b-v5`. No network was trained on real recordings and no GPU was used, so this note has no result about a machine.

**Hypothesis (V5-H1):** a network that has learned the distribution of the benefit of a new observation from teachers of other assets forecasts unseen assets better than the same network trained by the task losses only.
**Falsified if** the Holm-adjusted paired test over the five primary tasks does not exclude zero. **Not tested yet:** the campaign needs a GPU and the owner's approval.

## What was built

`wp13_evidence/v5`: a history encoder in continuous time, an evidence graph over single recordings, laws of the gain with their terms of pairs and triples, a domain code from a few labelled assets, four experts whose whole forecast
laws are mixed, a continuous hazard for lifetime, stochastic evidence, imputation by diffusion and by flow matching, and transfer to a new data set, setting or device in eleven ways. Around it: labels from teachers that never saw the
asset, a list of all fits, one farm per GPU, a cost estimate from measurements, scores, tables, explanations, gradient audits, job files, and a [runbook](../../research/b/v5/RUNBOOK-RUCHE.md) for the cluster. V3 is unchanged and is
the control. 61 arms are registered; each one changes one thing.

## What was checked

| Check | Result |
|---|---|
| A forecast without a recording equals a rerun in which it was never made | for all eight views, all histories and the stochastic arm, in double precision |
| Future recordings, labels and clauses change no earlier forecast | tested on every change |
| Every loss reaches the parts that it should and no other; no part is dormant | pending: runs in a clean clone of this commit, entered with the next one |
| New scorer and tables against the old ones, on 12 sealed forecasts of a fixture | equal to 2e-6; ranks differ where values are tied, on purpose |
| Tiny campaigns from the first fit to the report | pending: runs in a clean clone of this commit, entered with the next one |
| Real recordings through tiny networks | pending: runs in a clean clone of this commit, entered with the next one |
| Tests | pending: runs in a clean clone of this commit, entered with the next one |

## Found on the way

- **A fit that was cut by the end of a job went on with an old teacher** in the joint step and would have ended with other weights. Every campaign on Ruche would have met this. Fixed, with a test that failed before (B5-037).
- **Maps of low rank never reached DINOv2:** the installed library names its attention maps differently than the selection expected. Fixed for V3 and V5.
- **The comparison of two populations of teachers mixed two families of teachers**, which gave a domain effect where there was none. Fixed.
- **Ties decided ranks:** forecasts that are equal except for the last digits had different ranks. Now a difference below one millionth of the largest value is a tie (B5-030).

## Open

- Everything on a GPU: precision, memory, speed, and all campaigns. The job files wait for the owner.
- The text encoder stays frozen in every arm (B5-036) and was never run on this laptop.
- Onset of faults has no annotation, and no cohort is untouched. All later results are exploratory for the ten Nonastreda tools.
