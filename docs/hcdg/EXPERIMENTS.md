# Experiments (append-only)

Every run records its config hash, folds, seeds, commit and numbers.

## Exposure record

- 2026-12-22, planning: `docs/v8/V8_A1RWWF_REPORT.md` in the submodule was read, including its published outer-test
  results for A1rwWF. The outer labels had already been read four times in the HMM project. No HCDG-FP model
  existed, and no HCDG-FP choice was scored on outer data.
- 2026-12-22, planning: wear readings of all 10 tools were used to study what B means. Any later test of the
  `unit_id` settings on Nonastreda is therefore exploratory.

## Runs

None yet.

### 2026-12-22, step 1 audits (no model)

| Audit | Output | Data | Seed |
|---|---|---|---|
| Lag differences | `audits/wear_lags.json` | All 512 readings; also readings before 90, 110 and 130 µm | none |
| Meaning of B | `audits/units.json` | All tool, chip and workpiece photos; all readings; force index | 20261222, 2,000 permutations |

Commit: the one that adds this entry. Main numbers are in `data_dictionary.md`.

Correction to the planning notes: B3 and B4 share a recording in 127 of 128 runs, not 127 of 133. The 133 counted
five missing runs that have no recordings.

### 2026-12-22, step 2 audit (no model)

| Audit | Output | Data | Seed |
|---|---|---|---|
| Effect of copied pass durations on the clock | `audits/clock.json` | All 512 pass durations; no labels | none |

The statement that the largest effect at a scored query is 36 s also used the registered eligibility flags.

### 2026-12-22, step 4: stored WP09 forecasts and simple controls

| Run | Output | Splits | Seed |
|---|---|---|---|
| `scripts.run_baselines` | `results/step-04-baselines.json` | 40 registered inner pairs; controls also on all 90 | none; WP09 used seed 0 |

### 2026-12-22, step 5: grid convergence

| Run | Output | Data | Seed |
|---|---|---|---|
| `scripts.check_convergence`, strict limit | `results/step-05-convergence-strict-limit.json` | grades and schedules of fold 0 training tools | none |
| `scripts.check_convergence`, split node | `results/step-05-convergence.json` | same | none |

### 2026-12-23, step 6: no-sensor models

| Run | Output | Splits | Seed |
|---|---|---|---|
| `scripts.run_no_sensor`, dispersion up to 0.4 | `results/step-06-no-sensor-narrow.json` | 90 inner | WP09 inspection draws: fold number |
| `scripts.run_no_sensor`, dispersion up to 1.6 | `results/step-06-no-sensor.json` | 90 inner | same |
| `scripts.check_convergence`, two larger dispersions added | `results/step-05-convergence.json` | fold 0 training tools | none |

### 2026-12-23, steps 7 and 8: heads and ledger

| Run | Output | Splits | Seed |
|---|---|---|---|
| Exploration of wear error by source, not kept as code | none; nine tools fitted, tenth inspected | all 10 tools | none |
| `scripts.run_heads sources` | `results/step-07-sources.json` | 90 inner | none |
| `scripts.run_heads variants` | `results/step-07-variants.json` | 90 inner | unit scenarios: Sobol, 0 |
| `scripts.run_heads differences surfaces text` | `results/step-07-{differences,surfaces,text}.json` | 90 inner | none |
| `scripts.run_heads shortlist` | `results/step-07-shortlist.json` | 90 inner | none |
| `scripts.run_core` | `results/step-08-core.json` | 90 inner | none |

Exposure record: while looking for stored outage scores, WP09's own published outer-test scores were printed on 2026-12-23. They
are not results of this model and were not used in any choice.
### 2026-12-23, step 9: combinations, candidates and gates

| Run | Output (`results/`) | Splits | Seed |
|---|---|---|---|
| `scripts.run_combinations sensors network adapter` | `step-09-{sensors,network,adapter}.json` | 90 inner | neural: 0, 1, 2, averaged |
| `scripts.diagnose_gate` | `step-09-diagnosis.json` | 40 inner pairs | none |
| `scripts.run_life` | `step-09-life.json` | 90 inner | G_NN: 0 |
| `scripts.check_life_permutation` | `step-09-life-permutation.json` | 90 inner, 200 exchanges of force between tools | 0 to 199 |
| `scripts.run_discovery` | `step-09-discovery-{simulation,real}.json` | simulation; ten leave-one-tool-out sets | 100 replicates, Rhino 30 |
| `scripts.simulate_latents` | `step-09-latents.json` | simulation | 3 |
| `scripts.run_structure` | `step-09-structure.json` | 90 inner | none |
| `scripts.run_joint` | `step-09-joint.json` | 90 inner | none |
| `scripts.check_filters` | `step-09-filters.json` | three tools | 3 per particle number |
| `scripts.run_robustness separate copies` | `step-09-robustness-{separate,copies}.json` | 90 inner, no guard | views: tool and view name |
| `scripts.run_final`, before the photo guard | `step-09-final-no-photo-guard.json` | 90 inner | none |
| `scripts.run_final` | `step-09-final.json` | 90 inner | none |
| `scripts.run_outages` | `step-09-outages.json` | 40 inner pairs, 28 views | views: tool and view name |
### 2026-12-23, step 10: sealed outer evaluation

| Run | Output | Splits | Seed |
|---|---|---|---|
| `scripts.predict_outer`, commit `80ab16b` | `data/predictions/` | 10 outer | none |
| `scripts.score_outer` | `results/step-10-outer.json` | 10 outer | tool bootstrap of WP09: 0 |
| `scripts/recompute_outer.py`, separate process | `results/step-10-recomputed.json` | 10 outer | none |

Exposure record: this is the first and only time outer scores of HCDG-FP were computed. The outer labels had been read four times before by the HMM project.

### 2026-12-23, step 12: life evidence, force in the wear rate, cutting edges (inner splits, after the outer test)

| Command | Output | Data | Seed |
|---|---|---|---|
| `run_step12 wear`, `score` at `a3f379f` | `results/step-12-force.json` (round one) | 90 inner splits | none |
| `run_step12 score` at `048fa17` | `results/step-12-force-2.json` (both rounds) | 90 inner splits | none |
| `run_step12 diagnose` | `results/step-12-diagnosis.json` | 10 tools, left out in turn | none |
| `run_edges harmonics`, `edges` | `results/step-12-harmonics.json`, `step-12-edges.json` | recordings and grades before the limit | permutations: 0 |
| `run_edges power` | `results/step-12-power.json` | 24 simulated datasets | [12, replicate, spread] |
| `run_edges low-noise` | `results/step-12-low-noise.json` | grades before the limit | none |
| `run_edges worst` | `results/step-12-worst.json` | 90 inner splits, measured wear | none |

No candidate passed H2. No outer score was computed.

### 2026-12-23, step 11: one wear model across datasets (measured wear)

| Command | Output | Data | Seed |
|---|---|---|---|
| `run_fleet sources` | `results/step-11-sources.json` | Nonastreda, NASA, MATWI | fixed in script |
| `run_fleet simulation` | `results/step-11-simulation.json` | 63 simulated datasets | [15, population] |
| `run_fleet score` | `results/step-11-score.json` | 29 tools, each dataset left out | [13, dataset, tool, references, draw] |
| `run_fleet no-conditions` | `results/step-11-no-conditions.json` | NASA and MATWI | same |

Gate H1 not passed: NASA with 4 references (error), MATWI (coverage of set 5). Nonastreda grades of all ten tools were used as measured wear; no
forecast of the frozen model was scored.

### 2026-12-23, step 14: effects of the settings, their transport, discovery on MATWI and NASA

| Command | Output | Data | Seed |
|---|---|---|---|
| `run_step14 effects` | `results/step-14-effects.json` | NASA, MATWI, Nonastreda; settings, first-pass load, measured wear | exact permutations, none |
| `run_step14 transport` | `results/step-14-transport.json` | target dataset left out of every effect | draws of step 11: [13, dataset, tool, references, draw] |
| `run_step14 screen` | `results/step-14-screen.json` | 480 simulated datasets, 40 per cell | fixed in script |
| `run_step14 graph` | `results/step-14-graph.json` | 238 readings of 18 MATWI and NASA tools, each tool left out in turn | none |

H4a: depth and steel pass, feed does not. H4b: not replicated in MATWI. H4c: passed for MATWI (settings from NASA), not for the other four
targets. H4d: one method passes the screen; the load edge is not found. No outer score was computed.

Note: `screen` and `graph` were run from `run_step14` at `f824fc3`. They are now parts of `run_discovery`, because no script that makes forecasts may
import the discovery code; `graph` was run again from there with the same result. Seeds of the simulated datasets: [replicate, length of graph and version name].

### 2026-12-23, step 13: time series, vision and text across datasets

| Command | Output | Data | Seed |
|---|---|---|---|
| `extract_common series photos text mantis` | `data/common/*.npz` (digests in `results/step-13-audit.json`) | recordings and photos of Nonastreda, MATWI, NASA | none |
| `run_step13 audit` | `results/step-13-audit.json` | counts only | none |
| `run_step13 read`, `gate` at `a0775b4` | `results/step-13-read.json`, `step-13-gate.json` (round one) | 41 tools, each left out | labelled tools: [16, dataset, tool, tools, draw] |
| `run_step13 read-2`, `gate-2`, fixed at `4c23d06` | `results/step-13-read-2.json`, `step-13-gate-2.json` (round two, last) | same | same |
| `run_step13 forecast` | `results/step-13-forecast.json` (round one) | 29 tools with a known life | reference tools of step 11: [13, dataset, tool, tools, draw] |
| `run_step13 forecast-2` at `a3fb9b2` | `results/step-13-forecast-2.json` (round two) | same | same |
| `run_step13 reading-error` | `results/step-13-reading-error.json` (diagnosis) | from the two files above | none |
| `run_step13 text`, `mantis` | `results/step-13-text.json`, `step-13-mantis.json` | as round one | as round one |

H3a passed in round two only, H3b and H3c not passed. The Nonastreda wear grades of all ten tools were used, each tool left out in turn; no outer
forecast was scored.

### 2026-12-23, step 15: trust in readings, measured wear bands, synthetic tools

| Command | Output | Data | Seed |
|---|---|---|---|
| `run_step15 trust` | `results/step-15-trust.json` | all three datasets, reference tools 2, 4, 8, each testable tool left out | draws of step 11: [13, dataset, tool, references, draw] |
| `run_step15 weights` | `results/step-15-weights.json` | Nonastreda, weight of other datasets 1, 2, 4 | as above |
| `run_step15 synthetic`, `fidelity` | `results/step-15-synthetic.json`, `step-15-fidelity.json` | Nonastreda, 50 synthetic tools per draw | as above; generator [17, tool, references, draw, fold], classifier [19, tool, broken] |
| `run_step15 direct` | `results/step-15-direct.json` | stored scores of `trust` and `synthetic` | none |
| `extract_patches` | `data/common/*-patches.npy` (not in git) | 695 MATWI and 220 Nonastreda photos | none |
| `run_step15 develop` | `results/step-15-develop.json` | six MATWI sets for design, each left out in turn | 0 |
| `run_step15 measure` | `results/step-15-measure.json` | trained on these six, scored once on eleven others, at `5b3d985` | 0 |
| `run_step15 transfer` | `results/step-15-transfer.json` | layer from MATWI, 1 or 2 labelled Nonastreda tools, scored once | [15, tool, references, draw] |
| `run_step15 life` | `results/step-15-life.json` | eight MATWI sets with a known end | draws of step 11 |

Gates: N missed, M passed, M2 missed, L missed, S missed (D-125). `develop` was scored twice: first with the measured band as
the only photo reading, then with both readings; the file holds the second run and lists the measured band on its own as well. `life` was run twice, because the first run failed while printing; both runs give the same numbers. No outer score was computed.

### 2026-12-23, step 16: the final model consolidated (inner splits, after the outer test)

| Run | Output (`results/`) | Splits | Seed |
|---|---|---|---|
| `forecast --check` | `step-16-reproduced.json` | the 10 outer models, compared with the seal; no outcome read, no score | none |
| `run_step16 errors` | `step-16-errors.json` | 90 inner | none |
| `run_step16 comparators` | `step-16-comparators.json` | 90 inner | none |
| `run_step16 slope` | `step-16-slope.json` | 90 inner | none |
| `run_step16 records` | `step-16-records.json` | 40 paired inner | none |
| `run_step16 rates` | `step-16-rates.json` | 40 paired inner | none |
| `run_step16 ahead` | `step-16-ahead.json` | 40 paired inner, from the stored runs of `records` and `rates` | none |
| `run_step16 late` | `step-16-late.json` | 40 paired inner | view draws of step 9 |

Rules in D-126 to D-130 and D-133, results in D-131, D-132, D-134 and D-135. `rates` failed a unit test before its first run (one value on a grid that needs two) and
was corrected before anything was scored. `plot_model` draws stored outer forecasts and outcomes; it computes no score.
