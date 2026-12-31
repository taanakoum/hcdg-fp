# Step 20: V4, a neural generative model of wear (research extension A)

**Date:** 27 December 2026. **Base:** step 18 at `1a66a5f`. **Branch:** `step-20-a-neural-generative`. Specification: *Project 14 A V4, Neural Generative Degradation Dynamics*.
The model is built and tested on made-up tools. **No real tool has been fitted or scored with it**; those runs need the cluster and the owner's approval.

**Hypothesis:** at the same present wear, the recorded history of a tool improves the joint forecast of its next 200, 400 and 800 s of wear.
**Falsified if** the matched comparison with the arm that hides every predicted change shows no gain over the ten tools, or the gain is gone with narrower strata.

## What was built

| Part | Modules in `wp12_research/v4` |
|---|---|
| Neural state of 193 numbers, regimes, memory, individual effect | `state`, `dynamics`, `memory` |
| Three laws of wear: Gamma, positive flow, intensity with jumps (main arm) | `increments`, `splines`, `paths` |
| Observation laws with an error that stays with the tool | `emissions` |
| Learned proposal with exact correction, filter with rewind | `posterior`, `filter` |
| History before and after a reading; neural CDE and GRU-D as other guides | `history` |
| Losses, training in stages, gradients into the encoders | `objectives`, `training`, `pipeline`, `end_to_end` |
| Rivals: flow matching, diffusion, direct survival | `rivals`, `alternatives` |
| Circumstances: outages, noise, wrong clocks, matched wear | `circumstances` |
| Gradient audit, studies, scores, report | `audit`, `studies`, `refine`, `scoring` |
| Job lists, command line, trial of the cards | `jobs`, `cli`, `pilot` |

40 new arms, each one change away from the arm it is compared with, and three earlier models as references. A test compares the settings of every pair.

## What was checked

[HANDOFF.md](../../research/a/v4/HANDOFF.md) lists the commands and their results. [requirements.csv](../../research/a/v4/requirements.csv) names the test of each requirement,
[ARMS.csv](../../research/a/v4/ARMS.csv) the requirements of each arm.

## An external audit on the way

An audit of an unfinished commit named twelve faults. All were accepted and corrected before any real row was fitted. Those that would have changed results, and others that our own
tests found, are in [NEGATIVE_RESULTS.md](../../research/a/v4/NEGATIVE_RESULTS.md). The most serious: tools that choose the length of the training were still inside the readers, and equal
present wear was made by replacing ranks.

**A second audit, 29 and 30 December.** Twelve more faults, all true, all corrected, and ten that were found while correcting them: [REPAIR_VERIFICATION.md](../../research/a/v4/REPAIR_VERIFICATION.md).
Those with the greatest effect: training tools and forecast tool were described by different encoders, failed forecasts were left out of the averages, and the calibration of the readings could hardly move.

## The campaign

Four waves: the main question first, then its other seeds, what II.7 requires, and what II.2 to II.6 compare, with the simulations of known truth at the end. A fifth with further seeds, arms and pairs is optional. See section 5 of the [runbook](../../research/a/v4/RUCHE_RUNBOOK.md).

## What comes next

1. The owner reviews the job files in `jobs/research/a/v4`, copies the package and sends `start`.
2. Pilot and wave 1: one seed, all ten tools, the main question.
3. `continue`: other seeds, required arms, bad data, numerics, the comparisons of part II, simulations.
4. Scores, audits, report, hand-over. Without wave 5 a single change is judged by one seed, and the report says so.
