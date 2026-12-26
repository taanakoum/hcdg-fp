# Track B: how to run it

Written for somebody who has the repository and wants to repeat or continue the work. The design is in `AMENDMENT-1.md`, choices in `DECISIONS.md`, what was found in `FINDINGS.md`, the current state in `HANDOFF.md`.

## 1. Install

Python 3.11 in an environment of its own. Never install into `p14`.

```bash
# Bash
python -m venv ../state-b/venvs/cpu
../state-b/venvs/cpu/Scripts/python -m pip install -r envs/research/b/requirements-cpu.lock
git submodule update --init external/HMM-model
```

```powershell
# PowerShell
py -3.11 -m venv ..\state-b\venvs\cpu
..\state-b\venvs\cpu\Scripts\python.exe -m pip install -r envs\research\b\requirements-cpu.lock
git submodule update --init external/HMM-model
```

Everything that is written goes below `P14_STATE`; the repository stays clean.

```bash
export P14_STATE=D:/Project14/p14-parallel/state-b OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=-1
PY=$P14_STATE/venvs/cpu/Scripts/python.exe
```

```powershell
$env:P14_STATE = 'D:/Project14/p14-parallel/state-b'; $env:OMP_NUM_THREADS = '2'; $env:PYTHONDONTWRITEBYTECODE = '1'; $env:PYTHONUTF8 = '1'; $env:CUDA_VISIBLE_DEVICES = '-1'
$PY = "$env:P14_STATE/venvs/cpu/Scripts/python.exe"
```

## 2. Test

```bash
"$PY" -B -m pytest -q --import-mode=importlib -p no:cacheprovider tests/research/b
```

```powershell
& $PY -B -m pytest -q --import-mode=importlib -p no:cacheprovider tests/research/b
```

The tests need no recordings and no GPU. The three tests of the pretrained encoders are skipped where the weights are missing.

## 3. A complete small campaign on synthetic data

```bash
C=configs/research/b/fixture.yaml
"$PY" -B -m wp13_evidence.run --config $C --stage preflight            # prints the path of the job list
"$PY" -B -m wp13_evidence.run --config $C --stage resume --manifest <job list>
for s in report detect ablate explain transfer; do "$PY" -B -m wp13_evidence.run --config $C --stage $s --manifest <job list>; done
```

```powershell
$C = 'configs/research/b/fixture.yaml'
& $PY -B -m wp13_evidence.run --config $C --stage preflight
& $PY -B -m wp13_evidence.run --config $C --stage resume --manifest <job list>
foreach ($s in 'report','detect','ablate','explain','transfer') { & $PY -B -m wp13_evidence.run --config $C --stage $s --manifest <job list> }
```

`resume` runs every unfinished job in order, in one process. To score in a process of its own, run the stages by name: `--stage predict --row all`, then `--stage seal --row all`, then `--stage score --row all`.

## 4. Stages

| Stage | Writes below `$P14_STATE/runs/<campaign>/` |
|---|---|
| `prepare` | recordings in the common form, into `$P14_STATE/data/<data set>` |
| `simulate` | the synthetic world with its digests |
| `cache` | native tokens, into `$P14_STATE/cache/tokens` |
| `preflight` | what is missing on this machine, the splits, the job list |
| `pretrain`, `train`, `teacher`, `calibrate`, `gain` | one folder per job: checkpoint, history, status |
| `predict`, `seal`, `score` | sealed forecasts, the list of seals, scores |
| `report` | `overview.csv`, `comparisons.csv`, `per_asset.csv`, `sources.csv`, `regimes.csv`, `ages.csv`, `interactions.csv`, `conflicts.csv`, `utility.json`, `summary.json` |
| `detect` | alarms on the held-out assets, with the operating curves |
| `ablate` | finished students with the router off, with the utilities of other queries, and with their mean |
| `transfer` | 0 to 8 labelled target assets, every way to use them |
| `explain` | evidence records; with `--task <name>` also single regions against random deletions |

Useful options: `--row <n>` or `--row all`, `--shard i/n` for array jobs, `--stop-after <epochs>`, `--limit <jobs>`, `--threads`, `--device cuda --require-cuda` (stops instead of falling back to the CPU).

Every job leaves `status.json`: PLANNED, RUNNING, SUCCEEDED, FAILED or BLOCKED, with the reason. Repeat the same command to go on; finished jobs are not repeated.

## 5. Campaigns

| File | Purpose | Where |
|---|---|---|
| `fixture.yaml` | every stage on a tiny synthetic world; its numbers mean nothing | CPU |
| `synthetic-{task,redundant,xor,null}.yaml` | worlds in which the value of each source is known; predictions are written down in `synthetic-task.yaml` | CPU |
| `pilot.yaml` | real Nonastreda recordings through every stage, few updates, one fold; supports no claim | CPU |
| `tokens.yaml` | native tokens of all data sets | GPU |
| `full.yaml` | the registered comparison: ten folds, three seeds, sixteen arms | GPU |
| `transfer.yaml` | every data set held out once, then 0 to 8 target assets | GPU |
| `device.yaml`, `setting.yaml` | held-out camera, machine or rig; held-out working conditions | GPU |

GPU jobs: `jobs/research/b/README.md`. They need the owner's approval.

## 6. Rules that the code enforces

- A forecast is sealed before an outcome is read, and only sealed forecasts on the list are scored.
- A teacher never labels an asset that it was trained on.
- A checkpoint, a seal and a job list are never overwritten. Another version of the code needs a new list.
- A task without labels on a data set gives a reason, not a number.
