# Step 19: track B, evidence whose value is learned from other assets (V3)

**Date:** 26 December 2026. **Base:** `84d27d4` with the foundation of step 17 (`def7d33`) merged. **Branch:** `step-19-b-evidence`, local. Nothing was trained to a result and no GPU was used.

**Hypothesis:** a network that was taught what a recording was worth on other assets uses recordings on unseen assets better than the same network without this lesson.
**Falsified if** the Holm-adjusted paired test over the five primary tasks does not exclude zero. **Not tested yet:** the campaign (6,382 rows) needs a GPU and the owner's approval.

## What was built

`wp13_evidence`: recordings as events with their clocks, eight views of every query, pretrained and trainable encoders, a causal history network, heads for wear, damage, grade, lifetime, onset and fault, cross-fitted teachers, V3's gain
and pair networks as the control, and the evidence field of [Amendment 1](../../research/b/AMENDMENT-1.md) as the candidate. Around them: calibration, alarms, explanations, adaptation, splits by asset, device, setting and data set, sealing
before scoring, reports, job files and synthetic worlds with a stated truth.

## What was checked

| Check | Result |
|---|---|
| Eight views against a replay in which the concealed recordings were never made | equal; the test found four leaks through clocks on the way (B-017) |
| Labels of held-out assets | changing them changes no fit and no forecast |
| Interrupted fit against an uninterrupted one | equal weights |
| GPU check, rehearsed on the CPU with the registered network | passed; says nothing about a GPU |
| Tests | all suites passed in a clean clone of `78bdfd3`. Later changes were tested module by module; the complete suites run in the first job on the cluster |

## Results about the data, without any model

All ten Nonastreda tools ran at 4,000 rpm. T9 was probably fed about 20% faster and T10 about 20% slower. MATWI's table of settings is wrong for three sets and part of a fourth. The Nonastreda grade repeats the wear reading and
is no second outcome. Methods, checks and limits: [FINDINGS.md](../../research/b/FINDINGS.md).

## What failed

- **The first recovery study tested nothing** (B-036). Its worlds were so smooth that even a perfect reader gained almost nothing from a new recording. They were rebuilt with a stated truth for every query (B-037). The new study has not run.
- **The first pilot on real recordings stopped twice**, on a cut history and on a teacher without a validation asset (B-035). Both are fixed with tests. It was then stopped, because long fits belong to the cluster.
- **Corrections taken from teachers made students worse** in a fixture (loss 0.92 to 1.44). A student now accepts them only if they help on its own validation assets (B-022).

## Limits

- The ten Nonastreda tools have been used before: everything on them is exploratory.
- Status and onset have no result on real data until two raters and a third person have filled in the forms.
- The text encoder Qwen was never run on this laptop.
