# For `docs/hcdg/EXPERIMENTS.md` (append)

### 2026-12-26 and 27, track B (steps 19 and 21): no result about a machine yet

No network was fitted to answer a hypothesis about machines. What ran on the laptop checks code, with one exception in the first row. None of its numbers is a result.

| Run (`state-b/runs`, not in git) | What it is | Data | State |
|---|---|---|---|
| `b-synthetic-task`, code `8cb5feb1` | first recovery study: do V3 and the evidence field find a gain that is known? Tiny network | 12 synthetic assets | finished, and **failed to test anything**: the plain network was no better than a constant for the damage type (0.744 against 0.738), so no method had a gain to find. The worlds were rebuilt with the plain network only, before any other arm was looked at (B-036, B-037) |
| `b-synthetic-task`, code `619f27d2` | the same study in the new worlds | synthetic assets | 2 of 23 jobs, then stopped: long fits belong to the cluster |
| `b-pilot` | first fits of V3 on real recordings, meant to find errors before a campaign | one fold | stopped on purpose when the owner reserved long fits for the cluster. It found two errors in the code (B-035); it was never scored |
| `v5-fix-*` | the V5 campaign from the first fit to the report, tiny networks | synthetic assets | see `docs/hcdg/progress/step-21.md` |
| gpu check, rehearsal | the steps of the GPU check on the CPU | synthetic assets | passed; says nothing about a GPU |

Registered, not started; each needs a GPU and the owner's approval. The sizes come from `--stage plan`:

| Campaign | Config (`configs/research/b/`) | Rows |
|---|---|---|
| V3 against the evidence field | `full.yaml` | 6,382 |
| B V5, 78 arms, 10 folds; three seeds for the arms of the hypotheses, one for the others | `v5/full.yaml` | 8,055 with `v5-dense-flops`, whose depth the profile has to count first |
| Rehearsal of B V5 on real recordings, tiny networks | `v5/rehearsal.yaml`, `v5/rehearsal-transfer.yaml` | 538 and 43 |
| V5 on a new data set | `v5/transfer.yaml` | 6,419 |
| V5 on a new setting | `v5/setting.yaml` | 1,699 |
| V5 on a new device | `v5/device.yaml` | 456 |
| V5 in four worlds with a stated truth; optional, last | `v5/synthetic-*.yaml` | 146 each |
| Time and memory | `v5/profile.yaml` | 124 |

Questions about the data that needed no fit are answered in `docs/research/b/FINDINGS.md` (F-1 to F-6).
