# Rows for `docs/hcdg/COMPLIANCE.md`

Append as a section "Research extension A". One line per group; the full matrix with files, tests and evidence per item is
[requirements.csv](../requirements.csv) (checked by `python -B -m scripts.research.a.status --check`).

| Requirement | Source | Status on 26 December 2026 | Evidence |
|---|---|---|---|
| Own clone, own state folder, frozen foundation, no shared file written | Prompt A, 2 | done | `docs/research/a/branches.jsonl`; `p14_common.cli boundary` before every commit |
| Targets and encoders | Prompt A, A1; App. A 3.1, 3.2 | built, tested on synthetic tools; frozen encoders run on the GPU | rows A1-01 to A1-13 |
| Dynamic model and filter | A2; C1 to C3; App. A 3.3 | built, tested; checked on one real row | rows A2-01 to A2-14; the 5 s target for the median life is **not met** ([R2](../RESULTS.md)) |
| Future paths, life, competitors | A3; App. A 4 | built, tested | rows A3-01 to A3-08 |
| Experiments E0 to E9 | A4; chapter E | programmed; **not scored yet**, except E8 | rows A4-00 to A4-12 |
| E10 on new tools | A4; E1 | cannot | nobody has unseen tools with measured wear |
| Items an audit found missing: places, shared errors, small encoders, probes, worst tools, missing data, clocks, devices, alarms | owner, 26 December; 2.2, 1.3, B4, B5, D1, E2, E3 | built and tested | rows A5-01 to A5-15 |
| Degradation memory as an extension, V3.1 as its control | owner, 26 December | built and tested on made-up tools; no real result | rows A6-01 to A6-03 |
| Unknown speed, feed and depth of Nonastreda | owner, 26 December | done: one speed confirmed, feed and depth not; no value invented | [R1](../RESULTS.md) |
| Ruche | F1; 7 | job files written, **not submitted** | waits for the owner's review |
| No old scheduler, no combined model, nothing learned from track B | Prompt A, 1 | done | no import of `wp13_evidence` in `wp12_research` |

**Historical items replaced by the new specification**

| Item | Rationale |
|---|---|
| Fixed 0.5 um grid for the wear distribution | A learned state of several numbers does not fit on a grid. The grid stays the reference for the static law |
| One seed-free core model | The model is learned; its random spread is part of the result |
| Factor-by-factor evidence of step 7 | One joint density of all readings of a recording, so that shared errors are counted once |
