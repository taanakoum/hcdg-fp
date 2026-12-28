# Track A: where the work stands

Short, and rewritten at every stop. History is in [RESULTS.md](RESULTS.md) and `git log`; the rules are in [PROTOCOL.md](PROTOCOL.md) and [v4/PROTOCOL.md](v4/PROTOCOL.md).

**Date:** 28 December 2026. **Branch:** `step-20-a-neural-generative`, from `step-18-a-progression`. The three branches of track A are on GitHub, in the public repository `taanakoum/hcdg-fp` (public by the decision of the owner, 28 December 2026); `main` is unchanged. **Nothing has been submitted to Ruche.**

| Part | State |
|---|---|
| V3.1, its memory extension, controls and studies | written; fixtures pass; see [requirements.csv](requirements.csv) |
| V4: 40 arms, audit, studies, scores | written; fixtures pass; see [v4/requirements.csv](v4/requirements.csv) and [v4/ARMS.csv](v4/ARMS.csv) |
| Ruche: jobs, environment, runbook, packing of results | written and checked without a cluster: [v4/RUCHE_RUNBOOK.md](v4/RUCHE_RUNBOOK.md) |
| Scores of the new models on real tools | **none** |
| Side studies with real data | R1 cutting conditions, R2 filter, E8 transfer between data sets |

No model of a real tool is fitted on the laptop.

## Next, in this order

1. The owner reviews `jobs/research/a/v4` and allows the first submission.
2. Copy the package `handoff-a/ruche`, `bash install.sh`, then `submit.sh --submit all`: one chain from the check to the archive.
3. Made-up tools with a known truth are read **before** any score of a real tool.
4. Scores and audits, then the report and the hand-over.

## Waiting for the owner

- Review of the job files, and which cards may be used.
- Permission to download two data sets nobody here has seen (Mendeley zpxs87bjt8, figshare 28589216).
- Confirmation needs new tools with their own wear measurements.
