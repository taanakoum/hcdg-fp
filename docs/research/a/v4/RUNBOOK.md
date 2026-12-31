# V4 on one computer: checks, a small complete run, the report

Fits of real tools run on Ruche only: [RUCHE_RUNBOOK.md](RUCHE_RUNBOOK.md). This page holds what a laptop can do. PowerShell, from the folder of the repository:

```powershell
$py = "D:\Project14\p14-parallel\state-a\venv\Scripts\python.exe"  # torch 2.7.1+cu118, the version of Ruche
$env:PYTHONPATH = "."; $env:P14_STATE = "D:\Project14\p14-parallel\state-a"; $env:HF_HUB_OFFLINE = "1"; $env:OMP_NUM_THREADS = "1"
```

Run one test file at a time, or a few beside each other. The whole suite at once takes the computer for itself.

| What | Command | Takes |
|---|---|---|
| all V4 tests | `& $py -B -m pytest -p no:cacheprovider --import-mode=importlib -q tests/research/a/v4` | see [HANDOFF.md](HANDOFF.md) |
| processor against GPU | `& $py -B -m pytest -p no:cacheprovider --import-mode=importlib -q tests/research/a/v4/test_a_v4_devices.py` | minutes |
| does everything named exist? | `& $py -B -m scripts.research.a.status --check` | seconds |
| job files | `& $py -B -m scripts.research.a.check_jobs` | seconds |
| is this folder ready for real rows? | `& $py -B -m wp12_research.run --config configs/research/a/v4/full.yaml --stage preflight` | seconds |
| which rows would there be? | `& $py -B -m wp12_research.run --config configs/research/a/v4/full.yaml --stage manifest --out <empty folder>`; with uncommitted changes add `--dirty` | about a minute |

## A small complete run

The stage `fixture` runs two arms on made-up tools with next to no training: physical process, reader, four training stages, sealed forecasts, scores. More arms with
`--arms a43,a42,...`. The audits are left out, they have tests of their own. The results carry the word SYNTHETIC and say nothing about a tool.

```powershell
& $py -B -m wp12_research.run --config configs/research/a/v4/full.yaml --stage fixture --out <empty folder>
```

## Where things are

| Under `$P14_STATE` | |
|---|---|
| `cache/` | outputs of the frozen encoders |
| `checkpoints/` | checkpoints, named by everything that made them |
| `runs/<row>/` | `row.json`, `status.json`, `fit.json`, sealed forecasts, scores |
| `v4/lists/<commit>-<digest>/` | job lists; never changed. On Ruche `v4/now` is a link to the newest |
| `pools/` | log, use of the card and summary of every pool |
| `reports/` | tables |

## If something stops

| Message | Meaning | Do |
|---|---|---|
| `the checkpoint has another ...` | it belongs to another version, arm or scope | nothing to repair; the row fits its own |
| `was made from other settings of ...` | the settings changed after the list was made | make a new list |
| a row stays `RUNNING` without a process | the process was killed | start the pool again; the claim runs out by itself |
| `no particle supports the readings` | the model gives a reading no probability anywhere | the row fails and is reported; do not raise the noise |
