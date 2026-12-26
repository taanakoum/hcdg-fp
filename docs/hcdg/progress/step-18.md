# Step 18: the V3.1 progression model (research extension A)

**Date:** 25 and 26 December 2026. **Base:** the frozen foundation `def7d33`. **Branch:** `step-18-a-progression`. The model is built and tested on synthetic
tools. **No forecast of a real tool has been scored**; that is step 20.

**Hypothesis:** the history of a tool says more about its next 200, 400 and 800 s of wear than its present wear does.
**Falsified if** the paired energy score of `full` is not better than that of `level_only` at the same damage information, over the ten development splits and three seeds.

## What was built

`wp12_research`, one module per part named in the prompt, and what the owner asked for in addition:

| Part | Modules |
|---|---|
| Targets, matched pairs | `progression_targets`, `matches` |
| Force, photos, sentences: frozen Mantis, DINOv2, Qwen3 and small networks from scratch | `encoders`, `readers`, `prepare` |
| History of the tool | `graph`, `histories` |
| Wear process with a lasting and a passing rate, degradation memory | `process`, `memory` |
| Joint law of the readings, shared errors, offsets of the four places | `observations`, `conditional_innovations` |
| Filter, restart, late evidence | `smc`, `replay` |
| Future paths, crossing, life, coarse operator | `path_scores`, `survival`, `resolution` |
| Competitors that never help the main model | `mechanisms`, `histories` |
| Fitting, forecasts, end-to-end tuning, studies on fitted models | `train`, `joint`, `evaluate`, `run`, `studies` |
| Missing data and doubtful clocks, alarms, other data sets, new devices | `availability`, `scenarios`, `decisions`, `domains`, `devices` |
| Made-up tools with a known truth | `fixture`, `worlds` |

73 candidates and controls are registered in `configs/research/a/candidates.yaml`; the rules are in `docs/research/a/PROTOCOL.md`.

## What was checked

| Question | Answer | Where |
|---|---|---|
| Do the parts do what they say? | tests `test_a_*` pass on synthetic tools | `docs/research/a/requirements.csv` names the test of each item |
| Is the filter right? | For the static law it gives the evidence and the wear of the exact grid of the earlier steps. On a real row its risks repeat within 0.01, its median life does not repeat within the target of 5 s | R2 in `docs/research/a/RESULTS.md` |
| Does a wear law carry over between data sets? (E8) | Worse on MATWI and NASA, no clear gain on Nonastreda | `docs/research/a/results/transfer.md` |
| Speed, feed and depth of Nonastreda | One speed for all ten tools, measured from the force. Feed and depth cannot be recovered and stay hidden | R1 |

## Mistakes and what came of them

Seven lessons (42 to 48) are ready for the skill file in `docs/research/a/integration/lessons.md`. The most costly: a filter that agreed with itself and was wrong,
and three outputs of one network taken for three independent measurements.

## Limits

- Everything on the ten tools is exploratory: they have been looked at since step 7.
- The laptop can carry the 60 primary rows. About 690 further rows need the cluster, and its job files wait for the owner's review.
