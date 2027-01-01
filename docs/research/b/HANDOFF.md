# Handoff of track B

For whoever continues or merges this track. How to run things is in `RUNBOOK.md`, why they are built this way in `DECISIONS.md`. The machine-readable state is a file `status.json`
that is not kept here, because it is true for one commit and one state folder only. Write it when the track is handed over: `python -B -m scripts.research.b.status --write <file>`.

## 1. Fixed points

| | |
|---|---|
| Base | `84d27d49522115567f1bcd8944e8901c12624db5` (main) |
| Foundation | `def7d333f0213a8a073ee45fcebb5b33e7119052`, merged unchanged as `7f1c394` |
| Common contract | `p14-common/1.0`; SHA-256 of `docs/research/common/CONTRACT.md`: `135fbcbfcaee0ad6a52f96a0c0a1c3064e5cd322fe4e96fbe8a3cc167020b524` |
| Branch | `step-19-b-evidence` at `2fcd4d5`, local only, nothing pushed. This file was completed on `step-21-b-v5`, which continues it |
| Owned paths | `wp13_evidence/`, `configs/`, `tests/`, `scripts/`, `docs/`, `envs/`, `jobs/` each below `research/b`, and `docs/hcdg/progress/step-19.md` and `step-21.md` |
| Submodule | `af87d7f4a4918c4976f34bdefe3d2b385c775f8f`, read only |
| Protected files | 284, digest `1e21d59a...`, the same before and after |

## 2. Install and test

```bash
python -m venv ../state-b/venvs/cpu
../state-b/venvs/cpu/Scripts/python -m pip install -r envs/research/b/requirements-cpu.lock
git submodule update --init external/HMM-model
export P14_STATE=D:/Project14/p14-parallel/state-b OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=-1
```

The results of all suites stand in `docs/hcdg/progress/step-19.md` (V3) and `step-21.md` (V5).

## 3. State

The code of V3 and of the evidence field is complete up to the campaigns. No network of this track was trained to a result. `status.json` counts the requirements and the rows of every list from the files; 61 requirements of V3: 54 passed on fixtures,
4 checked on the CPU, 1 implemented, 2 blocked (annotation, untouched cohort).

The second generation, B V5, builds on this branch: `step-21-b-v5`, with its own [handoff](v5/HANDOFF.md) and [runbook for Ruche](v5/RUNBOOK-RUCHE.md). V3 is a control in its main campaign (`v3`, `field` and `plain` in wave 0), so the campaign of V3
alone does not have to run first.

## 4. Failed runs, and what came of them

| Run | What happened | What came of it |
|---|---|---|
| `b-synthetic-task`, code `8cb5feb1` | finished, but tested nothing: the plain network learned nothing from any source | the worlds were rebuilt with a stated truth (B-036, B-037); the new study has not run |
| `b-pilot`, code `36be1fb7` | stopped in the first fit: an asset had lost its stored history | fixed, with a test (B-035) |
| `b-pilot`, code `cc0da30a` | stopped in a teacher without a validation asset | fixed, with a test (B-035) |
| `b-pilot`, code `d03be0fa` | stopped on purpose after two of 19 jobs | long fits belong to the cluster |

## 5. Missing

- **A free GPU.** No number of this track was computed on one. The rehearsal of the GPU check on the CPU passed with the registered network (17 million parameters with trainable signal and image readers); the check itself waits.
- **Approval of the job files** for Ruche. The repository allowed the cluster for step 9 only; the change of scope is written down in `jobs/research/b/README.md` and needs the owner.
- **Annotation of onset and fault** by two people and a third. Without it, status and onset have no result on real data.
- **An untouched cohort.** Everything here is development evidence.
- **The Qwen reader** has read only two invented clauses on this laptop, to measure its rounding (B-042). It runs over all clauses in the token part of the first job.

## 6. Registered GPU jobs

Nothing was submitted. The first job is `v5/start.sbatch`: tokens, check and profile on one GPU (`v5/RUNBOOK-RUCHE.md`, section 4); no campaign of V3 or V5 starts without it. The campaign of V3 is `full.yaml` with 6,382 rows (240 pretraining, 30 plain, 300 teachers, 480 gain fits, 30 calibrations, 5,300 forecasts, seal and score), then
`transfer.yaml`, `device.yaml` and `setting.yaml`. The time limits in the files are guesses until the check has measured the speed. If the full campaign turns out too long, drop seeds or arms before the first score is read, and write down which.

## 7. Limits of the science

- Five small groups of assets: 10 tools, 17 sets, 15 tools and 25 bearings. A comparison over ten tools finds only large effects.
- Remaining life exists on Nonastreda only and means the crossing of 110 um read from a curve afterwards.
- Gains of a source are gains for this forecaster. A negative one shows misuse by the model, not a harmful sensor.
- The synthetic worlds were made by the same person as the method.
- Selective prediction, Shapley values and partial information need a search of earlier work before anybody calls the combination new.

## 8. Go on

1. Follow the [runbook](v5/RUNBOOK-RUCHE.md): set up, check, tokens, measure. Then the owner decides with the measured hours.
2. Recovery in the synthetic worlds first. If a known value is not found there, the main campaign cannot be interpreted.
3. Copy the entries of `integration/` into the central ledgers when the branch is merged.
