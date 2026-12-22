# HCDG-FP build plan

Approved by the owner on 22 December 2026. The [handbook](docs/handbook/Project14_HCDG_FP_Complete_Implementation_Handbook.md)
is the design source. This file says what is built, in which order, and where the plan departs from the handbook.

**Question:** does the evidence available at each machining pass improve the predicted time to the 110 µm wear limit,
on tools the model has never seen?

## Decisions made by the owner

- Existing WP09 results are the baselines. No WP09 model is retrained.
- The registered label set `nonastreda-wear-v1` is reused.
- Each test tool is predicted by a model trained on the other 9; cross-validation inside those 9 does the tuning.
- The meaning of B is inferred from data, in a form that carries over to other datasets.
- The HMM repository's synthetic text (maintenance logs) is reused.

## Build steps

Every step ends with all tests run, a progress note, a check against this plan, and an update of the lesson skills.
Work continues to the next step without waiting (owner, 22 December), except where a gate fails or a decision is the
owner's.

| Step | Builds | Must pass |
|---|---|---|
| 0 | Repository, pinned submodule, rules, environment | Owner's confirmation |
| 1 | `manifest.json`, lag audit, tests of what B means, data dictionary | G0: digests resolve, lag table matches |
| 2 | `contracts.py`, `events.parquet`, `parents.parquet`, separate outcome store | Schema tests; no labels in runtime data |
| 3 | `folds.json`, frozen query list | Split tests; exactly 357 scored queries, selected by the evaluator only (D-017) |
| 4 | Adapters, stored WP09 forecasts, query map, exclusions | Stored inner forecasts reproduce 526 s; outer rows sealed |
| 5 | `dynamics.py`, `numerics.py`, `survival.py` | G1: section 23 values, mesh refinement, simulated recovery |
| 6 | Exposure-only model, inspection baseline, measured-wear ceiling | Fully masked run equals exposure-only |
| 7 | `features.py`, `heads.py`, `calibration.py` | G2 |
| 8 | `lineage.py`, `filter.py` | Five section 21 fixtures; replay equals a fresh run; G0 causality test |
| 9 | `train.py`: sensor combinations, dropout training, then neural variants one at a time | G3 and G4 on inner data |
| 10 | `eval.py`, sealed predictions, release package | A second process rebuilds every number |

**Stop rule after step 8:** if the best label-free model does not beat exposure-only on the inner score, work stops
and the result is reported. Neural variants are not used as a rescue.

## Handbook sections mapped to steps

| Handbook section | Step | Files | Tests | Gate |
|---|---|---|---|---|
| I.1 label audit | 1 | `scripts/audit_wear_lags.py`, `docs/hcdg/data_dictionary.md` | lag table | G0 |
| I.2 conflicts between plans | all | `docs/hcdg/DECISIONS.md` | – | – |
| I.3 estimand | 3, 4, 10 | query list, `eval.py` | `split` | G0, G3 |
| I.4 minimum model | 5-8 | core modules | all core tests | G1, G2 |
| I.5 query processing | 8 | `filter.py`, `lineage.py` | `release`, `filter` | G0 |
| I.6 learning from changes | 7 | `heads.py` | `calibration` | G2 |
| I.7 neural variants | 9 | `heads.py`, `train.py` | per variant | G3 |
| I.8 robustness training | 9 | `train.py` | `release` | G4 |
| I.9 selection | 7, 9 | `train.py`, `configs/wp10_hcdg.json` | `split` | G3 |
| I.10 acceptance checklist | 10 | release package | – | all |
| 0-1 scope and evidence audit | 1 | `docs/hcdg/CLAIMS.md` | – | G0 |
| 2 data model | 2 | `contracts.py` | `schema`, `clock` | G0 |
| 3 causal graphs | 2, 8 | `contracts.py`, `lineage.py` | `lineage` | G0 |
| 4 degradation model | 5 | `dynamics.py` | `clock`, `transition` | G1 |
| 5 heads and calibration | 7 | `features.py`, `heads.py`, `calibration.py` | `calibration` | G2 |
| 6 provenance | 8 | `lineage.py` | `lineage`, `release` | G0 |
| 7 filter and numerics | 5, 8 | `numerics.py`, `filter.py` | `transition`, `filter` | G1 |
| 8 survival | 5 | `survival.py` | `survival` | G1 |
| 9 causal discovery | not run | `discovery.py`, disabled | – | G5 |
| 10 losses | 5, 7, 9 | `dynamics.py`, `heads.py`, `train.py` | `calibration` | – |
| 11 transfer, robustness | 9 (robustness only) | `eval.py` | `release` | G4; G6 not run |
| 12 training protocol | 3, 7, 9 | `train.py` | `split` | G3 |
| 13 experiments, gates | 4-10 | `eval.py` | – | G0-G4 |
| 14 risk register | all | progress notes | – | – |
| 15 repository contract | all | package layout | all listed tests | – |
| 16-17 novelty, literature | after 10 | – | – | G7 not run |
| 18 claims ledger | 1, 10 | `docs/hcdg/CLAIMS.md` | – | – |
| 19-20 build order | 0-10 | this file | – | – |
| 21 fixtures | 8 | `tests/` | five fixtures | G0 |
| 22 orchestration, release | 9, 10 | `train.py`, `eval.py` | `split` | – |
| 23 verification code | 5 | `tests/` | reference outputs | G1 |

Test names are short for `tests/test_hcdg_<name>.py`.

## Design

### What B means

**Working answer:** B1-B4 are four persistent physical locations on the tool, most likely its cutting edges, each
photographed once per run. This is an inference. No source found so far states it.

| Evidence (step 1 scripts) | Finding |
|---|---|
| Tool photos (no labels used) | Match the same B one run later in 10/10 tools; no match between different tools, or in chip and workpiece photos |
| Wear at the same B | Falls in 1 of 472 pairs, against 189 of 502 neighbouring pairs |
| Offsets between B's | Persist within a tool (mean odd/even-run correlation 0.89) but differ by tool |
| Force | 123 of 128 runs have three distinct recordings of about 97 s, which argues against four views of one cut |

Details and limits: [data dictionary](docs/hcdg/data_dictionary.md). The wear tests used labels from all tools.

**Unknown:** whether every edge cuts in every pass. B order is fixed, so this shifts an edge's exposure by at most
three passes. The v8 clock is kept.

**General form:** each observation has a `unit_id`, with three model settings chosen on inner data:
- `single`: one wear state, no units. For datasets without unit information.
- `unit_offset`: one wear state plus a persistent offset per unit.
- `unit_rate`: each unit has its own rate, sharing the tool's rate.

A single fleet-wide offset per block (handbook I.1) is kept as a control only, because offsets differ by tool.

**Endpoint:** the registered endpoint comes from one curve through all four B's, so it is a tool-average limit.
"Any edge reaches 110 µm" is a different task and is reported separately.

### Splits

- **Outer:** the 10 registered leave-one-tool-out folds, 9 training tools each.
- **Inner:** leave-one-tool-out within those 9, fitting on 8. Ridge heads and the process model need no early
  stopping, so no tool is spent as a monitor.
- **Final:** refit on all 9, predict the tenth once, in step 10.
- **Bridge:** the 4 registered inner rotations are also scored, to pair with stored A1rwWF inner forecasts.
- **Neural variants:** the number of epochs is the median from inner folds.

| Side effect | Mitigation |
|---|---|
| Tuning on few tools overfits | Short predeclared candidate list; simpler model wins ties; report how often each choice wins |
| Calibrating on fitted data | Calibrators see only out-of-fold residuals; check their scale at 7, 8 and 9 training tools |
| Long-lived tools dominate | Equal weight per tool in every loss and score |
| Outer labels already read four times | All Nonastreda results are exploratory; confirmation needs new tools |
| One tool drives the result | Per-tool table, leave-one-tool-out influence, tool-level bootstrap |

### Baselines and scores

- **Paired per query:** A1rwWF and A1rwWF+M3 (stored forecasts), elapsed life, constant, inspection baseline.
- **Context only:** A1rwW and A1rwW+M3. Only summaries are stored locally, so no paired test is possible.
- **Selection inside HCDG-FP:** equal-tool negative log probability of the crossing in fixed 60 s bins.
- **Against WP09:** MAE of the mean and the 90% interval score. Stored forecasts hold only mean, q05 and q95, so
  likelihoods cannot be compared.

### Labels

Scoring uses the registered 110 µm power-law endpoint. Isotonic, 90 µm and 130 µm endpoints are sensitivity checks.
Wear heads and dynamics train on raw readings only. Using training passes after 110 µm is tested as a choice (D-013).

### Synthetic text

The existing generators are called unchanged (`report_text`, `tool_logs`, registered `numbers` style; `words` is a
comparison). The Qwen3 embedding model stays frozen and pinned.

| Clause | Origin | Use |
|---|---|---|
| Force RMS bands | This pass's force | Force proxy |
| "Pass N, cumulative cutting time X s" | Clock | Removed before any head sees it |
| Chip and workpiece changes | Previous pass's photos | Chip/workpiece proxy, dated at that pass |

Clauses are embedded separately, because an embedding of the whole log carries the clock. Direct number parsing is
tried first, then Qwen. A clause counts only when its raw source feed is unavailable, and disappears if the source
was never acquired. Results describe derived text, not independent operator notes.

## Evidence that lowers expectations

A lab version of this core exists in the HMM repository at `d82e40c`, one commit after the pin
(`rca_analysis/hdp_lab/results`). Inner results, equal-tool MAE over all 10 folds:

| Model | MAE (s) |
|---|---:|
| Gamma process given measured wear | 445 |
| A1rwWF | 526 |
| A1rwWF fused into the gamma process | 617-629 |
| Elapsed life, as computed in that lab | 708 |
| Label-free gamma process, ridge on force and photo | 713-724 |

The label-free version did not beat elapsed life. Three things were not tried there and come first in step 7:
chip/workpiece numbers, per-unit structure, and one joint force and photo head.

## Where this plan departs from the handbook or the original prompt

| Topic | Original | Here | Reason |
|---|---|---|---|
| Inner split | 7 fit, 1 monitor, 1 validation | Leave one of 9 out, fit on 8 | Owner's decision |
| Main comparator | A1rwW+M3 on all rotations | A1rwWF and A1rwWF+M3 | No retraining; A1rwW forecasts are not stored |
| Step 4 | Run arm A | Import stored forecasts | Owner's decision |
| Score against arm A | Likelihood or interval score | MAE and interval score | Stored forecasts lack the full distribution |
| Block effect | Fleet-wide offset first | Per-tool unit effects | Offsets differ by tool |
| Lag 7 in table I.1 | 8.67% | 8.60% (38/442) | Arithmetic slip in the handbook |

## Defaults in force unless the owner objects

- Alarm costs are unknown, so 300 s and 600 s warnings are reported as a trade-off curve, not one policy.
- The core model is deterministic. Three seeds apply to neural variants only.
- MATWI and PHM2010 are supported by the interfaces but not run.
- Ruche is used only if step 9 needs it.

## Open questions

1. What does the Data in Brief paper (PMC12341703) say about run, block and the number of cutting edges? It could not
   be opened automatically. Needed by step 7, not before.
2. What is the GitHub address of the new private repository? Work is committed locally until then.
