# Hand-over of track A: V4 with V3.1 as its control

**30 December 2026.** Architecture, audits and jobs are complete and checked on small made-up fixtures. No fit on real tools exists; all of them are for Ruche. What two audits found and what was repaired:
[REPAIR_VERIFICATION.md](REPAIR_VERIFICATION.md), [NEGATIVE_RESULTS.md](NEGATIVE_RESULTS.md).

## What it is

| | |
|---|---|
| Base | `84d27d49522115567f1bcd8944e8901c12624db5` |
| Foundation, frozen | `def7d333f0213a8a073ee45fcebb5b33e7119052`, `step-17-foundation`, contract `p14-common/1.0`, bundle SHA-256 `0e412fb0...` in `handoff-a/foundation-ready` |
| V3.1 (control) | `step-18-a-progression` at `1a66a5f5795c8f88e138d4d23b9977f4a18fc01a` |
| V4 | `step-20-a-neural-generative`; it holds the repair branch. The package names its commit |
| Paths of track A | `wp12_research/`, `configs/research/a/`, `tests/research/a/`, `scripts/research/a/`, `docs/research/a/`, `envs/research/a/`, `jobs/research/a/`, `docs/hcdg/progress/step-18.md`, `step-20.md` |
| Status for programs | [status.json](status.json), [../status.json](../status.json), [ARMS.csv](ARMS.csv) |

## How far each part is

| | Written | Made-up tools | Real files | GPU | Real tools scored |
|---|---|---|---|---|---|
| V3.1 | yes | yes | encoders, folds, clocks, one fitted row | laptop card, readers | **no** |
| V4, 40 arms | yes | yes | feature stores and folds are read; nothing fitted | laptop card, double precision, against the processor | **no** |
| Ruche jobs | yes | syntax, headers, lists, small pools | no | **no** | **no** |

## Install

Laptop: [RUNBOOK.md](RUNBOOK.md). Ruche: [RUCHE_RUNBOOK.md](RUCHE_RUNBOOK.md), section 2; versions in `envs/research/a/requirements-linux.lock`. The submodule stays at
`af87d7f4a4918c4976f34bdefe3d2b385c775f8f` and is never changed.

## Tests

1 January 2027, Windows, Python 3.11, torch 2.7.1+cu118 (the version of Ruche), one process per file:

| What | Result |
|---|---|
| 58 test files of track A and `tests/test_repository.py`, each once on the present code, which does the same with fewer kernels (D37) | all 686 passed, none skipped, the four that compare processor and GPU on the laptop card among them |
| the code of `8fcc93c` against the present one, double precision, six arms (`a43`, `a42`, `a41`, `one_regime`, `particle_training`, `tilted_increments`), one update of every stage with and without an episode, and the score of a held-out tool | losses agree to 6e-15, gradients to 1e-12 of their size; the same parameters get a gradient |
| time of one update on the laptop card (MX450, 2 GB), `a43` at its real sizes on made-up tools, old and new one after the other | proposal stage 36 s, now 8 to 11 s; joint stage 53 s, now 27 s. Not measured on a V100: that is what the pilot is for |
| the 84 tests of the plan alone (`conformance prove`) | passed on exactly this code: [evidence.json](../plan/evidence.json). The gate is open |
| 31 December: the door of the controls opened on purpose, for the image quality of the recordings alone | both tests of the controls fail, as they should |
| the full gradient audit of the 34 arms without a rival or an end-to-end route, at their first weights, repeated on the present code | 34 passed; what it had found on 30 December is in [REPAIR_VERIFICATION.md](REPAIR_VERIFICATION.md) |
| the first job of Ruche without its GPU part, repeated on the present code: `--stage fixture` | 16 rows finished, both audits among them, 90 score files; the report was written from them |
| 30 December: one row of every kind through the job runner on made-up tools | main arm with its usual and matched forecasts, 18 circumstances, convergence, solver and long-step studies (the last with 3 updates in place of 600), all three rivals with their audits: finished. Not run: noise and shift, whose features the job `cache` makes; the end-to-end route, which needs ten tools and has a test file of its own |
| 30 December: the package, installed into an empty folder with its real 3 GB, then `submit.sh start` without `--submit` | installed; nine jobs in the right order |

Before the repairs, in a clean clone at `817aeb4` on 28 December 2026, Windows, Python 3.11, torch 2.14.1 for processors, without the package of track B:

| Command | Result |
|---|---|
| `python -B -m pytest -q --import-mode=importlib tests/research/common` | 109 passed |
| `python -B -m pytest -q --import-mode=importlib tests/research/a --ignore=tests/research/a/v4` | 322 passed, 1 skipped |
| `python -B -m pytest -q --import-mode=importlib tests/research/a/v4` | 166 passed, 4 skipped (they need a GPU) |
| the 4 GPU tests with torch 2.7.1+cu118 on the laptop card | 4 passed |
| `python -B -m wp12_research.run --config configs/research/a/v4/full.yaml --stage fixture` into an empty folder | 14 rows, 72 score files |
| `python -B -m pytest -q tests --ignore=tests/research` (earlier steps, default import mode) | 2 failed, 57 skipped, the others passed |

The two failures: `test_baseline_code_is_imported_only_through_the_adapter` found a line in `check_jobs.py` that edits the import path; corrected in the next commit.
`test_unseen_sets_are_not_among_the_ones_used_for_design` of step 15 reads `data/common/nonastreda-series.npz`, which is generated and not in git, so it cannot pass in a clean clone.

The check of protected files names 12 files of the submodule: they have other line ends than on the day the reference was made. Their content is that of the pinned commit.

## Runs

| | |
|---|---|
| Registered on Ruche | none; the scripts wait for the owner's approval |
| Rows prepared | V4: 318, 901, 2,071 and 1,080 in waves 1 to 4 (480 fits), 31,592 in the optional wave 5. V3.1: 70, 140, 50 and 80 in waves 1 to 4, 7,638 in wave 5 |
| Failed or stopped | V3.1 pretraining on the laptop, stopped on purpose: fits run on Ruche only. Its lists are replaced |
| Package for Ruche | `handoff-a/ruche`, made by `python -B -m scripts.research.a.package_ruche`; installed by its `install.sh`; started by `submit.sh --submit start`, then `continue` |
| Go on after a stop | send `submit.sh more` again: finished rows are skipped, interrupted ones continue |

## What is missing

| | Why |
|---|---|
| All fits, forecasts, scores and audits of real tools | need Ruche and the owner's approval |
| Confirmation | needs new tools with their own wear readings |
| Two data sets nobody here has seen (Mendeley zpxs87bjt8, figshare 28589216) | download not yet allowed |

## Limits of any result

- The ten tools have been scored many times. Everything on them is exploratory.
- One machine, one material, one spindle speed. Cutting speed, feed and depth are not published.
- Sentences come from the force and the photos. They are no independent source.
- Wear is read once per pass, so size and number of jumps cannot be identified on real tools.
- The registered endpoint is a crossing of a smoothed curve, not an observed failure.

## Entries for the shared files

Texts ready to append: [integration/](../integration/README.md). `experiments.md` and `claims.md` follow after the scores.
