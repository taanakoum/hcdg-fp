# From V3 to V5

For somebody who knows the package `wp13_evidence` as it was at step 19.

**V3 runs as before.** `python -m wp13_evidence.run --config <file>` looks at `version` in the file. Without it, or with `v3`, the old commands, arms, defaults and checkpoints apply. With `v5`, the command line of `wp13_evidence/v5/cli.py` takes over.

| V3 | V5 | Why |
|---|---|---|
| one configuration file | a main file and four parts: arms, folds, losses, hardware | the digest covers what can change a number; lists of arms and the machine stay outside, so a longer list finds finished fits |
| `resume`, array jobs with a shard | `farm`: one process per GPU that starts fits as long as memory allows | several small fits share one GPU, and any number of GPUs share one list |
| teachers per fold | thirty populations for all folds | 120 teacher fits instead of 300, and every training asset still has at least two teachers that never saw it |
| scores as one text row per forecast | one table of numbers per task and seal | 1.4 million forecasts |
| `FAILED` | `FAILED`, or `BLOCKED` where the data have no answer | the two mean different things for a reader |

## What changed in shared files of this track

`calibration.py`, `data.py`, `evaluate.py`, `explanations.py`, `heads.py`, `optim.py`, `run.py`, `scores.py`, `study.py`, `targets.py`. The meaning of V3's numbers is unchanged:

- A forecast of one Student law, and every other law of V3, is read and scored as before. Mixtures are recognised by the number of their parameters.
- `scores.py` and `evaluate.py` compute for many forecasts at once. On the twelve seals of a finished campaign the new scorer and the old one differ by at most 1e-15 in losses, gains and errors. The expected gain of mixtures is integrated in another way and differs by at most 1.3e-5.
- A checkpoint of V3 is refused by V5 unless it is used to start an encoder: `model.start_from` takes a list of tensors, compares names, shapes and the scope they were fitted on, and writes down what it took. Continuing an interrupted fit is a different thing and needs exactly the same network, code and data.

`p14_common`, the foundation of both tracks, was not changed.

## Commands

| V3 | V5 |
|---|---|
| `--stage preflight` | `--stage preflight --out <folder>`, then `--stage manifest --out <folder>` |
| `--stage resume --manifest <list>` | `--stage farm --manifest <list>` |
| `--stage pretrain`, `train`, `teacher`, `gain` with `--row` | `--stage train --manifest <list> --row <number or run ID>` |
| `--stage transfer` | a campaign of its own: `configs/research/b/v5/transfer.yaml` |
| `--stage report` | the same |
| – | `fixture`, `audit`, `profile`, `cost`, `status` |

An option that a stage does not read is an error in both.
