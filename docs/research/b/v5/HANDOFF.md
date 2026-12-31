# Handoff of B V5

For whoever continues or merges this work. Why it is built this way is in [DECISIONS.md](DECISIONS.md), what is compared in [PLAN.md](PLAN.md), how to run it on the cluster in [RUNBOOK-RUCHE.md](RUNBOOK-RUCHE.md), what changed against V3 in [MIGRATION.md](MIGRATION.md).

## 1. What is known and what is not

| Claim | State |
|---|---|
| Every part of the specification that is marked `FIXTURE_PASSED` in [requirements.csv](requirements.csv) exists as code and has the test named there | true on a laptop CPU, with networks of width 32 and synthetic recordings |
| The networks of registered size can be built and have the registered number of parameters | tested |
| A campaign runs from the first fit to the report, survives interruptions and names what failed | tested with tiny campaigns, on synthetic assets and on recordings of NASA and CWRU |
| Every demand of the plan is met by code that the campaign really runs | audited demand by demand, repaired where it was not so (DECISIONS B5-043 to B5-053). The repairs have module tests; the complete suites and every arm run in the first job on the cluster |
| The networks run on a GPU, in the stated precision and memory | **not known.** No GPU was available |
| `v5` forecasts better than a control on any machine | **not known.** No V5 network was trained on real recordings, and no number in this folder says anything about that |

## 2. Fixed points

| | |
|---|---|
| Branch | `step-21-b-v5`, on top of `step-19-b-evidence`; pushed, not merged |
| Foundation | `p14_common` at `def7d33`, unchanged |
| Control | V3 and the evidence field run under their own configurations and by their own code |
| Owned paths | those of track B, and `docs/hcdg/progress/step-21.md` |
| Submodule | `af87d7f`, read only |

## 3. Install and test in a clean clone

```bash
git clone -b step-21-b-v5 <this repository> repo && cd repo
git submodule update --init external/HMM-model
python -m venv ../venv && ../venv/bin/python -m pip install -r envs/research/b/requirements-cpu.lock      # Windows: ..\venv\Scripts\python
export P14_STATE=<an empty folder> OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=-1
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider tests/research/b/v5
python -B -m wp13_evidence.run --config configs/research/b/v5/full.yaml --stage fixture --out <new folder> --arms v5,v5-plain
```

Neither needs recordings or the other track. The tests of the pretrained encoders are skipped if their weights are not in the local cache (`python -B -m scripts.research.b.fetch_encoders` gets them). The fixture ends with a report whose first line says that its numbers mean nothing.

## 4. Where things are

| Path | Content |
|---|---|
| `wp13_evidence/v5/design.py` | all arms and what each of them changes; the steps of an arm |
| `model.py`, `backbone.py`, `evidence_graph.py`, `utility.py`, `experts.py`, `domain.py`, `lifetime.py`, `flows.py`, `latent.py`, `tasks.py` | the network and its laws |
| `native.py`, `tuning.py` | how much of the pretrained encoders and of the history may learn |
| `teachers.py`, `objectives.py`, `train.py` | labels of gains, losses, stages |
| `jobs.py`, `farm.py`, `cost.py`, `cli.py` | the list of a campaign, its rows, the use of the GPUs, the command line |
| `transfer.py`, `imputation.py`, `tops.py`, `comparators.py` | new domains, imputation, comparison methods |
| `scoring.py`, `worth.py`, `report.py`, `explain.py`, `audit.py` | scores, tables, explanations, gradients and dormant parts |

A new arm is one line in `design.ARMS` and one in `configs/research/b/v5/arms.yaml`. Steps that it shares with others are found and not repeated.

## 5. Missing

- **Everything that needs a GPU:** the check with the rehearsal on real recordings, the profile, precision in bf16, memory, and every campaign. The job files wait for the owner's approval.
- **The real text encoder was never run here**, because the laptop had too little free memory. The tests use a small double with its interface; the test with the registered one runs in the first job on the cluster. It learns in the three native arms only (B5-058).
- **Annotation of onset and fault, and an untouched cohort.** As for V3: onset has no result on real recordings, and everything is development evidence.
- **Lives that end.** Lifetimes have labels on Nonastreda, NASA and XJTU-SY only; `life-matching` needs complete lives and says so where there is none.

## 6. Traps

- The code digest is part of every run. A change of the package makes a new campaign: work in a second clone while one is running.
- `hardware.yaml` and the list of arms are outside the digest on purpose, except for the precision.
- A row that is `BLOCKED` with a reason is an answer (the data cannot say), not an error. Rows that failed stay failed until `--stage status --retry`.
- Two equal fits on a CPU differ in the sixth digit when two threads add in another order. Compare with a tolerance.
- Every binding line of the plan has a row in `conformance.csv`. Who renames or removes a test that is named there changes the row too; `python -B -m scripts.research.b.plan_check` says what is missing, and `--plan <file>` compares with the text itself.
- The arms `v5-native-…` read recordings during training. They need the data package on the node, not only the tokens.
