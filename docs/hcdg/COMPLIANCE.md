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
| 9. Combinations, robustness training, variants | I.7, I.8 | done | `progress/step-09.md`, `CANDIDATES.md`. Pretraining, alignment, attention and joint training not run: the adapters they build on were not admitted (D-057) |
| G3 and G4 | 13.4 | passed on inner splits | D-075, D-078. G4 uses a documented new set of 27 views; WP09 cannot be rerun on it |
| Every graph and algorithm the owner listed | Owner, D-048 | done | `CANDIDATES.md`, 32 rows with a result each |
| 10. Sealed predictions, independent recomputation | Section 22 | done | `data/predictions/SEAL.json`, `tests/test_step10_release.py`, `results/step-10-recomputed.json` |
| Labels never reach runtime code | Task 3 | done, re-tested each step | Label files blocked during the event build |
| Future changes leave earlier results identical | Task 3 | done | Event tables: `tests/test_hcdg_clock.py`. Forecasts: `tests/test_hcdg_filter.py` |
| Transforms fitted on allowed tools only | Task 3 | done | `test_heads_and_calibration_never_see_the_forecast_tool` |
| Equal-tool metrics with both controls | 13.3 | done | `eval.py` |
| First passage reported separately from mixture | 13.3 | partly | Ours is one distribution; WP09's stored files hold the mixture only |
| Package modules named as in section 15 | Task 2 | done | `wp10_hcdg/` |
| Every unit test listed in section 15 | Task 2 | partly | Table below |
| Append-only logs | Task 3 | done | |
| Release package, I.10 checklist, section 18 comparison | Task 6 | done | `release/README.md` |
| G5 discovery | 13.4 | not passed | Reported as an exploratory negative (D-064) |
| G6 transfer, G7 new tools | 13.4 | G6 tried for measured wear in step 11, not passed; G7 open | Sensor transfer untested |
| Step 11, owner's request: hierarchical model across datasets | Owner, 23 Dec | done; gate H1 not passed | `progress/step-11.md`, D-082 to D-086, D-098, D-099 |
| Step 12, owner's request after the outer test: repair on inner data only, coverage gate per tool, force in the rate, four-edge test | Owner, 23 Dec | done; gate H2 not passed | `progress/step-12.md`, D-087 to D-097 |
| Product survival of the first edge | I.2 | done, separate task | `scripts/run_edges.py`, `test_step12_edges.py` |

## Unit tests listed in section 15

| Test | Where |
|---|---|
| labels not in runtime | `test_hcdg_schema.py` |
| zero exposure; splitting clock without information; analytic survival; monotone thresholds; tail mass; no negative probability; low-step grid diffusion; numerical convergence; robust t likelihood; censor likelihood; deterministic seeded simulation | `test_hcdg_transition.py`, `test_hcdg_survival.py` |
| measured inspection scored before assimilation; no ID embeddings | `test_step06_no_sensor.py` |
| calibration isolated by fold; native frequency and time conversion; invalid channels masked | `test_hcdg_calibration.py` |
| conditional joint against sequential replacement; duplicate root; partial report overlap; raw feed against source dropout; delayed origin; permutations at equal origin; future prefix | `test_hcdg_lineage.py`, `test_hcdg_filter.py` |
