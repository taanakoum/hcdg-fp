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
