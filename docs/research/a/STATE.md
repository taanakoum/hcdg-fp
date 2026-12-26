# Track A: where the work stands

Short, and rewritten at every stop. History is in [RESULTS.md](RESULTS.md) and `git log`; the rules are in [PROTOCOL.md](PROTOCOL.md).

**Date:** 26 December 2026. **Branch:** `step-18-a-progression`, from the frozen foundation `def7d33`. **Nothing is pushed.**

| Part | State |
|---|---|
| Code of milestones A1 to A3, the missing items A5 and the degradation memory A6 | written; fixtures pass, see [requirements.csv](requirements.csv) for each item |
| Readers of the 60 primary rows (GPU) | running: seed 17 done, seed 43 under way; stored stages are reused by later copies of the code |
| Forecasts of the primary rows | one pilot row (T4, seed 17) fitted and sealed, **not scored** |
| Scores of the new model on real tools | **none** |
| Side studies with real data | R1 cutting conditions, R2 filter; E8 transfer between data sets ([transfer.md](results/transfer.md)) |
| Ruche | job files written, never submitted, waiting for the owner's review |

## Next, in this order

1. Freeze the committed code and write job lists: `RUN --stage prepare --out <lists>`.
2. `--stage simulate`: the memory must find a past where made-up tools have one, and none where they have none, **before** any memory score is read.
3. The 60 primary rows, then `--stage score` in a process of its own, then `--stage report`.
4. Extension rows (memory), secondary rows, interventions, tuning rows.
5. GPU evidence with `gpu_pilot.py` (F2), then the hand-over.

`RUN` is explained in [RUNBOOK.md](RUNBOOK.md).

## Waiting for the owner

- Review of the job files in [jobs/research/a](../../../jobs/research/a/README.md). About 690 rows beyond the primary ones are not practical on the laptop.
- Permission to download two data sets nobody here has seen (Mendeley zpxs87bjt8, figshare 28589216).
- E10 needs new tools with their own wear measurements.
