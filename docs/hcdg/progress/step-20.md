# Step 20: V4, a neural generative model of wear (research extension A)

**Date:** 27 December 2026. **Base:** step 18 at `1a66a5f`. **Branch:** `step-20-a-neural-generative`. Specification: *Project 14 A V4, Neural Generative Degradation Dynamics*.
The model is built and tested on made-up tools. **No real tool has been fitted or scored with it**; those runs need the cluster and the owner's approval.

**Hypothesis:** at the same present wear, the recorded history of a tool improves the joint forecast of its next 200, 400 and 800 s of wear.
**Falsified if** the matched comparison with the arm that hides every predicted change shows no gain over the ten development splits, or the gain is gone with narrower strata.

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

## What comes next

1. The owner reviews the job files in `jobs/research/a/v4`.
2. Ruche: check, cache, job lists, pilot, then the runs ([RUCHE_RUNBOOK.md](../../research/a/v4/RUCHE_RUNBOOK.md)).
3. Made-up tools with known truth are read before any score of a real tool.
4. Scores, audits, report, hand-over.
