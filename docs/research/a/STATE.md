# Track A: where the work stands

Short, and rewritten at every stop. History is in [RESULTS.md](RESULTS.md) and `git log`; the rules are in [PROTOCOL.md](PROTOCOL.md) and [v4/PROTOCOL.md](v4/PROTOCOL.md).

**Date:** 1 January 2027. **Branch:** `step-20-a-neural-generative`, which now holds `repair/a-v4-ruche-plan`. The repository `taanakoum/hcdg-fp` is public by the decision of the owner; `main` is unchanged. **Nothing has been submitted to Ruche.**

| Part | State |
|---|---|
| V3.1, its memory extension, controls and studies | written; fixtures pass; see [requirements.csv](requirements.csv) |
| V4: 40 arms, audit, studies, scores | written; fixtures pass; see [v4/requirements.csv](v4/requirements.csv) and [v4/ARMS.csv](v4/ARMS.csv) |
| Ruche: jobs, environment, runbook, packing of results | written and checked without a cluster: [v4/RUCHE_RUNBOOK.md](v4/RUCHE_RUNBOOK.md) |
| Use of the cards | a training step takes a quarter to a half of the time of 31 December, with the same numbers; one row per processor on every card of the user, wave 1 filled with later rows; bad nodes are left out: [v4/RUCHE_RUNBOOK.md](v4/RUCHE_RUNBOOK.md), section 5 |
| Code against the wording of the plan | read line by line by two auditors who had not built it, repaired, the rest declared: [plan/](plan/README.md). `submit.sh` and the packaging refuse while a demand is open |
| Scores of the new models on real tools | **none** |
| Side studies with real data | R1 cutting conditions, R2 filter, E8 transfer between data sets |

No model of a real tool is fitted on the laptop.

## Next, in this order

1. The owner reviews `jobs/research/a/v4`.
2. Copy the package `handoff-a/ruche`, `bash install.sh`, then `submit.sh --submit start`: check, features, lists, pilot, wave 1 and its tables.
3. `submit.sh --submit continue`: waves 2 to 4, tables, archive.
4. Read the tables in the order of section 8 of the runbook. Then decide whether the optional wave 5, first of all the two other seeds of every comparison, is worth its hours.

## Waiting for the owner

- Review of the job files, and which cards may be used.
- Permission to download two data sets nobody here has seen (Mendeley zpxs87bjt8, figshare 28589216).
- Confirmation needs new tools with their own wear measurements.
