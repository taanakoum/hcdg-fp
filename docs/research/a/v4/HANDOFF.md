# Hand-over of track A: V4 with V3.1 as its control

**State on 27 December 2026: code complete, tested on made-up tools, no real run.** Rewritten when the runs are finished.

## What it is

| | |
|---|---|
| Base | `84d27d49522115567f1bcd8944e8901c12624db5` |
| Foundation, frozen | `def7d333f0213a8a073ee45fcebb5b33e7119052`, `step-17-foundation`, contract `p14-common/1.0`, bundle SHA-256 `0e412fb0...` in `handoff-a/foundation-ready` |
| V3.1 (control) | `step-18-a-progression` at `1a66a5f5795c8f88e138d4d23b9977f4a18fc01a` |
| V4 | `step-20-a-neural-generative`; `git log -1` names the tip. Nothing is pushed |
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

@TESTS@

## Runs

| | |
|---|---|
| Registered on Ruche | none; the scripts wait for the owner's approval |
| Rows prepared | V4: 282 upstream, 3,680 first tier, 4,660 second tier. V3.1: 1,968 |
| Failed or stopped | V3.1 pretraining on the laptop, stopped on purpose: fits run on Ruche only. Its lists are replaced |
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
