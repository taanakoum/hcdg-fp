# Compliance with the task and handbook

Reviewed at the end of every step against [the task](TASK.md), [the handbook](../handbook/) and [PLAN.md](../../PLAN.md).
Where the owner later changed an instruction, the later one applies and is listed first.

## Changes made by the owner after the task was written

| Task says | Now | Decision |
|---|---|---|
| Inner folds 7 fit, 1 monitor, 1 validation (2.3) | Inner leave-one-out on 9 training tools; the 4 registered rotations are also scored | D-005 |
| Run arm A from the submodule (2.4) | Reuse its stored forecasts | D-004 |
| Stop after each step (2, 5) | Continue; stop for failed gates, blocked actions and owner decisions | D-019 |
| Stop and simplify when a gate fails (3) | If G3 fails: diagnose, then test discovery and other model families on one seed, inner splits only | D-043 |
| 10 x 4 x 3-seed runs (4) | The core is deterministic; three seeds for neural variants only | PLAN.md |

## Requirements

Status: **done**, **partly**, **open** (its step has not come yet), **cannot** (with the reason).

| Requirement | Source | Status | Evidence or reason |
|---|---|---|---|
| Submodule pinned, read-only, isolated | Task 0 | done | `tests/test_repository.py`, `tests/conftest.py` |
| Fresh `CLAUDE.md`; no copied hooks or ledger | Task 0 | done | `tests/test_repository.py` |
| Label file found, hashed, lag table reproduced | Task 1, I.1 | done | `audits/wear_lags.json` |
| Data dictionary; unresolved meaning limits claims | Task 1, I.1 | done | `data_dictionary.md`, D-011 |
| 1. Manifest and missing inputs | Section 20 | done | `manifest.json` |
| 2. Events, parents, separate outcomes | Section 20 | done | `tests/test_hcdg_schema.py` |
| 3. Folds and frozen queries | Section 20, I.3 | done | `tests/test_hcdg_split.py` |
| 4. Reference forecasts, mapping, exclusions | Section 20 | done | `results/step-04-baselines.json` |
| Block plus exposure, and another tool's evidence, as controls | I.9, I.10 | done | `results/step-07-variants.json` |
| Matched A1rwW+M3 comparator | I.3, G3 | cannot | Per-query forecasts stayed on the cluster. Its published score (456 s) covers folds 0-6 only. A1rwWF and A1rwWF+M3 are paired instead |
| 5. Process prior, kernel, survival, section 23 | Sections 4, 7, 8 | done | `results/step-05-convergence.json` |
| 6. Exposure-only model, inspection baseline | Section 20 | done | `results/step-06-no-sensor.json`, `tests/test_step06_no_sensor.py` |
| 7. Heads one at a time, out-of-fold calibration | I.4, 5.5 | done | `results/step-07-*.json`, `tests/test_hcdg_calibration.py` |
| 8. Lineage, filter, five fixtures | Sections 6, 7, 21 | done | `tests/test_hcdg_lineage.py`, `tests/test_hcdg_filter.py` |
| 9. Combinations, robustness training, variants | I.7, I.8 | partly | `progress/step-09.md`, `CANDIDATES.md`. The adapter saw photo tokens only, not the force and text tokens of I.7 A; the variants after it were not run (D-057). See the review below |
| G3 and G4 | 13.4 | passed on inner splits | D-075, D-078. G4 uses a documented new set of 27 views; WP09 cannot be rerun on it |
| Every graph and algorithm the owner listed | Owner, D-048 | done | `CANDIDATES.md`, 32 rows with a result each |
| 10. Sealed predictions, independent recomputation | Section 22 | done | `data/predictions/SEAL.json`, `tests/test_step10_release.py`, `results/step-10-recomputed.json` |
| Labels never reach runtime code | Task 3 | done, re-tested each step | Label files blocked during the event build |
| Future changes leave earlier results identical | Task 3 | done | Event tables: `tests/test_hcdg_clock.py`. Forecasts: `tests/test_hcdg_filter.py` |
| Transforms fitted on allowed tools only | Task 3 | done | `test_heads_and_calibration_never_see_the_forecast_tool` |
| Equal-tool metrics with both controls | 13.3 | done | `eval.py` |
| First passage reported separately from mixture | 13.3 | partly | Ours is one distribution; WP09's stored files hold the mixture only |
| Package modules named as in section 15 | Task 2 | done | `wp10_hcdg/` |
| Every unit test listed in section 15 | Task 2 | done | Table below; all 23 exist |
| Append-only logs | Task 3 | done | |
| Release package, I.10 checklist, section 18 comparison | Task 6 | done | `release/README.md` |
| G5 discovery | 13.4 | not passed | Reported as an exploratory negative (D-064) |
| G6 transfer, G7 new tools | 13.4 | G6 not passed: measured wear in step 11, sensors in step 13 (H3b); G7 open | `progress/step-11.md`, `progress/step-13.md` |
| Step 11, owner's request: hierarchical model across datasets | Owner, 23 Dec | done; gate H1 not passed | `progress/step-11.md`, D-082 to D-086, D-098, D-099 |
| Step 12, owner's request after the outer test: repair on inner data only, coverage gate per tool, force in the rate, four-edge test | Owner, 23 Dec | done; gate H2 not passed | `progress/step-12.md`, D-087 to D-097 |
| Step 13, owner's request: time series, vision and text for every dataset | Owner, 23 Dec; 5.1, 5.2, 5.4, 11.1 | done; H3a passed in round two, H3b not passed, H3c (life) not passed | `progress/step-13.md`, D-100 to D-108, D-113 to D-115, D-117 |
| Step 14, owner's request: causes learned from MATWI and NASA, used for Nonastreda | Owner, 23 Dec; section 9 | done; H4a passed for depth and steel, H4c for one target of five, no edge from load to wear found | `progress/step-14.md`, D-109 to D-112, D-116 |
| Step 16, owner's request: consolidate and explain the final model, check it against the plan | Owner, 23 Dec | done | `MODEL.md`, `progress/step-16.md`, D-126 to D-135 |
| Step 15, owner's request: the suitable dataset, a new approach for the other, synthetic data, three modalities | Owner, 23 Dec; 5.2, 11.1 | done; gate M (reading wear in MATWI) passed, N, M2, L and S missed | `progress/step-15.md`, D-119 to D-125 |
| Product survival of the first edge | I.2 | done, separate task | `scripts/run_edges.py`, `test_step12_edges.py` |

## Review of steps 0 to 12 against the whole handbook (23 December, D-100)

What follows was missing or different from the handbook. Earlier versions of this file did not say so clearly.

| Handbook | What was done instead | Consequence |
|---|---|---|
| 5.1 common sensor features in physical time, usable across datasets | WP02's 1 kHz descriptors, Nonastreda only | Sensor side could not transfer. Built in step 13 |
| 5.1, I.7 A Mantis force tokens (12 + 4) | Never computed or tested | D-057 covers photo tokens only. Tested in step 13 |
| I.7 A text tokens in the adapter | Not used | Same limit on D-057 |
| I.7 B to H pretraining, alignment, attention, joint training | Not run, by the rule of D-037 | Untested, not refuted |
| 3.3 every sensor informs wear or rate inside the filter | Force informs total life after the filter (D-051) | A departure; since step 16 force also updates the reported wear and rate, in one joint posterior |
| 5.2 geometry and registration of tool photos | Centre crop only | Step 13 aligns the edge between datasets; no measured band width |
| 5.2, 5.5 error scale depending on quality | One scale per head plus support guards | Tested in step 16: no gain |
| 11.1 sensor transfer between datasets, 1/2/4 target tools, pooled comparator | Step 11 transferred measured wear only | Built in step 13 |
| 13.1 comparators: discrete hazard, GRU-D, Kaplan-Meier, robust slope, naive product, CT-HMM | Not run | Closed in step 16, except GRU-D and CT-HMM |
| 13.2 delayed evidence: refilter against carry-forward | Refilter is used and tested; the comparison was not run | Closed in step 16 |
| 8 per-query covariance of wear and rate in the output | Not stored | Closed in step 16 |
| 11.1 MATWI at 200 um | 150 um in step 11 (D-083) | Wear readings in step 13 need no limit; life forecasts keep 150 um |
| PHM2010 | Not on this computer | Not used |

## Final review: the final model against the handbook

Step 16, for the frozen model of step 10. **Conforms**: built as described. **Departs**: built differently, with the reason. **Open**: not done.

| Section | Verdict | The final model |
|---|---|---|
| I.1 Meaning of B | Conforms | Audited; unresolved, so claims stay limited. B is used only to pair photos of the same position |
| I.2 Conflicts between plans | Conforms | Later clock, registered 110 um label, query before the inspection, one predictive distribution |
| I.3 Estimand | Conforms, one gap | 357 registered queries, mean and median, risk within 300 and 600 s, alarm curves. A1rwW+M3 cannot be paired |
| I.4 Heads | Departs | Photos and text as described. Force reads total life, not wear (D-051), with 36 of the 60 descriptors: with the 24 relative to the tool's start the error was larger (D-046) |
| I.4 No clock in the heads | Departs for force | Wear heads never see cutting time. The force regression does; its calibration is conditional on time, and exchanging force between tools destroys the gain (D-056) |
| I.4 State, inference, output | Conforms, tested late | Lognormal speed, start wear above zero, clock exponent chosen by fold, float64 grid, first passage. The individual speed was compared with a fleet speed only in step 16: better for wear 16 passes ahead, equal for remaining life (D-132, D-134) |
| I.4 Observation law | Conforms | Student-t with constant scale. Compared in step 16 with a Gaussian (fits slightly better) and a scale that grows with distance (no gain) |
| I.5 Order of a query | Conforms | Five fixtures of section 21 as tests |
| I.6 Learning from differences | Departs slightly | Same-B differences over one and two runs, squared instead of Huber loss |
| I.7 Neural variants | Partly | A tested and refused. B to H not run, by the rule of D-037 |
| I.8 Training with lost data | Departs | The training mix gained less than the admission threshold (D-075). Copies of the head without one photo, and masking of unsupported inputs, take its place |
| I.9 Falsification | Conforms | Block and time control, another tool's evidence. One fleet speed against own speed was missed until step 16 (D-129) |
| 2 Data and time | Conforms | Event tables, parent links, separate outcome store |
| 3 Causal structure | Conforms, one departure | Three separate graphs. The structure is assumed, not discovered. Force: see I.4 |
| 4 Degradation model | Conforms | Clocks 1 to 2; the optional clock below 1 was not run |
| 5 Heads and calibration | Conforms, simpler | Frozen encoders with small heads, left-out calibration, repeated errors discounted (generalised Bayes, disclosed). No measured band width; tool photos cropped at the centre |
| 6 Provenance | Conforms | Each recording once, raw before text, late data at its own date |
| 7 Inference | Conforms | Moment-preserving kernel, particle filter as a check, replay equals a fresh run |
| 8 Output | Conforms since step 16 | Every field of the list is in the record of `scripts.forecast` |
| 9 Discovery | Conforms | Off. G5 not passed, reported as a negative result |
| 10 Losses | Departs | Exact ridge and marginal likelihood instead of gradient training; Student-t likelihood in the calibration |
| 11 Transfer | Not achieved | Steps 11, 13 and 15; not part of the final model |
| 12 Protocol | Departs by the owner's decision | Leave one out inside nine tools (D-005); deterministic, so no seeds |
| 13.1 Comparators | Partly | Missing: A1rwW+M3, GRU-D, CT-HMM, a learned fusion network |
| 13.2 Ablations | Conforms since step 16 | Artificial synchronisation was not run: it would use photos before they exist |
| 13.3 Metrics | Conforms | Equal-tool scores, tool bootstrap, single tools, influence of each tool. CRPS and C-index not computed |
| 13.4 Gates | G0 to G4 passed | G2 with one target missed. G3 passed on the inner splits and the outer tests. G5 and G6 not passed, G7 open |
| 15 Repository | Conforms, one gap | Modules as named, every listed unit test, model card in [MODEL.md](MODEL.md); [forecasts cannot import discovery](../../tests/test_discovery_disabled.py). A preregistration for new tools is not written |
| 18, 22 Claims and release | Conforms | [Release package](release/README.md), sealed before scoring, recomputed by a separate process |

**Against [PLAN.md](../../PLAN.md):** every step from 0 to 10 was built and its gate reported. The stop rule after step 8 was not triggered.

## Unit tests listed in section 15

| Test | Where |
|---|---|
| labels not in runtime | `test_hcdg_schema.py` |
| zero exposure; splitting clock without information; analytic survival; monotone thresholds; tail mass; no negative probability; low-step grid diffusion; numerical convergence; robust t likelihood; censor likelihood; deterministic seeded simulation | `test_hcdg_transition.py`, `test_hcdg_survival.py` |
| measured inspection scored before assimilation; no ID embeddings | `test_step06_no_sensor.py` |
| calibration isolated by fold; native frequency and time conversion; invalid channels masked | `test_hcdg_calibration.py` |
| conditional joint against sequential replacement; duplicate root; partial report overlap; raw feed against source dropout; delayed origin; permutations at equal origin; future prefix | `test_hcdg_lineage.py`, `test_hcdg_filter.py` |
