# Track A runbook

How to install, check, run and score the V3.1 progression model. Commands run from the root of the repository. Nothing is written into the
repository: results go to the folder `P14_STATE`.

## Set up

| | PowerShell (laptop) | Bash (Linux, Ruche) |
|---|---|---|
| Python | `$py = 'D:\Project14\p14-parallel\state-a\venv\Scripts\python.exe'` | `py=$PROJECT14_PYTHON` |
| Results | `$env:P14_STATE = 'D:\Project14\p14-parallel\state-a'` | `export P14_STATE=$WORKDIR/p14-a/state` |
| Raw data | `D:\Project14\data` is the default | `export HCDG_RAW=$WORKDIR/p14_data/raw/nonastreda` |
| Extracted MATWI and NASA | `D:/Project14/data/extracted` is the default | `export P14_EXTRACTED=$P14_DATA/extracted` |
| Weights, offline | `$env:HF_HUB_OFFLINE = 1` | `export HF_HUB_OFFLINE=1` |

Installation: [envs/research/a](../../../envs/research/a/README.md). Below, `RUN` stands for
`& $py -B -m wp12_research.run --config configs/research/a/registered.yaml` (PowerShell) or
`"$py" -B -m wp12_research.run --config configs/research/a/registered.yaml` (Bash).

## Without real data: the fixture

Checks the whole path on synthetic tools, on the processor, in about two minutes.

```
<python> -B -m pytest -p no:cacheprovider --import-mode=importlib tests/research/a
RUN with --config configs/research/a/fixture.yaml:
    --stage prepare --out <folder>
    --stage resume  --manifest <folder>/primary.jsonl --device cpu
    --stage score   --manifest <folder>/primary.jsonl
```

## Real data

| Step | Command after `RUN` | Result in `P14_STATE` |
|---|---|---|
| 1. Check assets | `--stage preflight --verify` | report on the screen; an error if something is missing |
| 2. Frozen encoder outputs | `--stage cache --device cuda --require-cuda` | `cache/features`, `cache/trunk` |
| 3. Job lists (needs committed code) | `--stage prepare --out <lists>` | `primary`, `extension`, `secondary`, `tuning`, `interventions`, `challenge` as `.jsonl` |
| 4. One row: fit, forecast, seal | `--stage resume --manifest <lists>/primary.jsonl --row 0 --device cuda --require-cuda` | `runs/<run_id>` |
| 5. All rows that are not finished | the same without `--row`; `--minutes 60` starts no new row after an hour | |
| 5b. The same on one computer, side by side | `<python> -B -m scripts.research.a.local_queue --manifests <lists>/primary.jsonl,<lists>/secondary.jsonl`: readers on the GPU, the rest in three processes on the processor | logs in `logs/queue`; a file `stop` there ends it after the running rows |
| 6. Score, in a process of its own | `--stage score --manifest <lists>/primary.jsonl` | `runs/<run_id>/scores` |
| 7. Tables | `--stage report --manifest <lists>/primary.jsonl,<lists>/secondary.jsonl` (separated by commas) | [results](results) |

`--stage predict` only forecasts: it refuses a row without checkpoints. `--stage train` fits and does not forecast. `--stage seal` verifies seals.

## Studies on a fitted row

| Question | Command after `RUN` |
|---|---|
| Do particles, cells, draws, steps and random numbers matter? | `--stage filter --manifest <list> --row N` |
| What do the rate readings change? | `--stage explain --manifest <list> --row N` |
| One forecast in numbers | `--stage rollout --manifest <list> --row N --pass 20` |
| How much of a reading does the history already say, and are the errors left over independent (3.3)? | `--stage conditioning --manifest <list> --row N` |
| How many substeps does the process need, and could one learned long step replace them (4.1)? | `--stage resolution --manifest <list> --row N` |
| Where does the width of a forecast come from: particles, paths, fits, few tools, the tool itself, the future (C3)? | `--stage uncertainty --manifest <list> --row N` |
| What do the damage and rate features reveal (B4)? | `--stage probes --manifest <list> --row N` |
| Signed error against exposure, one panel per tool (E3) | `<python> -B -m scripts.research.a.figures`, after `--stage report` |
| Does the wear law carry over between data sets (E8)? | `--stage transfer` |
| Does the pipeline find a change that was put into made-up tools, and none that was not (D2)? | `--stage simulate --row 10` (cohorts per check; `--tool past,no-past` for some checks or worlds, `--sizes 10,30` for the number of training tools; several processes can share the work) |
| GPU evidence (F2) | `<python> -B -m scripts.research.a.gpu_pilot --part encoders --manifest <list> --row N`; other parts: `precision`, `filter`, `joint`, `latency` |

## When something goes wrong

| Message | Meaning and action |
|---|---|
| `is being written by another job` | another process holds the row. If it is really gone (power cut), delete the named `lock` file |
| `no checkpoint of stage ... for these settings` | `predict` was asked for a row that was never fitted: use `resume` |
| `row ... was made from another configuration` | the YAML changed after the list was written: write new lists |
| `CUDA is not available` | there is no fallback to the processor. Give `--device cpu` on purpose or repair the GPU |
| status `FAILED` in `runs/<run_id>/status.json` | reason and trace are in the file; `resume` tries the row again |

A stage is stored under the digest of everything it depends on, so a changed setting recomputes only the stages behind it.
The laptop's GPU has 2 GB: run one GPU job at a time.

## Ruche

[v4/RUCHE_RUNBOOK.md](v4/RUCHE_RUNBOOK.md) covers the complete way for V4 and for V3.1 as its control. The scripts wait for the owner's review; nothing has been
submitted. [jobs/research/a](../../../jobs/research/a/README.md) has the older scripts for single V3.1 rows.
