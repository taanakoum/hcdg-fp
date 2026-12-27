# Running B V5 on Ruche

For the person who starts the jobs. It goes from an empty account to the tables on the laptop, in the order in which things have to happen. Every command is run from the root of the clone.

**State of this package.** Nothing has been submitted. The code was tested on a laptop CPU with tiny synthetic campaigns; no V5 network has been trained on a GPU or on real recordings. Therefore no run time is given here: section 5 measures it, section 6 turns it into hours, and only then is the campaign started. Every submission needs the owner's approval (`submit.sh` prints its commands and submits nothing without `--submit`).

## 1. What will run

| Campaign | File in `configs/research/b/v5/` | Question | Fits and forecasts |
|---|---|---|---|
| Profile | `profile.yaml` | seconds and memory of every kind of fit, how many fit on one GPU at once | 102 rows: 74 fits, 23 sets of forecasts |
| **Main** | `full.yaml` | all registered arms and ablations, 10 folds, 3 seeds | 11,040 rows: 6,180 fits, 4,640 sets of forecasts |
| Transfer | `transfer.yaml` | a whole data set is new; 0, 1, 2, 4 or 8 labelled assets of it | 6,299 rows: 6,195 fits, 6,100 sets of forecasts |
| Held-out setting | `setting.yaml` | cutting or running conditions that were never seen | 1,339 rows: 945 fits, 345 sets of forecasts |
| Held-out device | `device.yaml` | a camera position that was never seen (MATWI only) | 360 rows: 252 fits, 92 sets of forecasts |
| Recovery | `synthetic-{task,redundant,xor,null}.yaml` | synthetic worlds in which the value of every source is known | 138 rows: 106 fits, 24 sets of forecasts each |

A row of a list is one fit, one set of forecasts, or one small CPU step; in the transfer campaign a row adapts a network and forecasts with it, so it counts as both. Arms share every step that is identical for them, so the main list is much shorter than arms × stages × folds × seeds.

**Waves of the main campaign.** Each wave is sealed and scored as a whole. The registered comparison is wave 0; no arm and no setting may change after its outcomes were opened.

| Wave | Seeds | Arms | Rows |
|---|---|---|---|
| 0 | 17, 43, 101 | tier 1: `v5`, `v5-free`, `v5-plain`, `v5-dense`, `v5-large`, `v4`, `plain`, `v3`, `field`; also the ten robustness scenarios | 4,468 rows: 1,260 fits, 3,080 sets of forecasts |
| 1 | 17 | tier 2: the comparisons that the specification asks for | 1,649 rows: 1,200 fits, 410 sets of forecasts |
| 2 | 43, 101 | the same with the other seeds | 3,259 rows: 2,400 fits, 820 sets of forecasts |
| 3 | 17, 43, 101 | tier 3: finer ablations | 1,603 rows: 1,260 fits, 330 sets of forecasts |
| 4 | – | teachers without one data set, for the effect of the population on a gain | 61 rows: 60 fits |

If the time does not suffice for everything, stop after a wave, never inside one. Waves 0 and 1 answer all registered hypotheses with one seed for the ablations.

## 2. Limits of the cluster that the jobs respect

| Partition | Used for | Limit |
|---|---|---|
| `gpua100` | all fits and forecasts | 24 h, four A100 per user, eight cores per GPU |
| `cpu_med` | sealing, scoring, tables | 4 h |
| `gpu` (V100) | only as a fallback, section 11 | 24 h, eight per user, no bf16 |

The login node copies, installs and submits; it computes nothing. Compute nodes have no internet. The environment is `p14-b`; the existing `p14` is never touched. All jobs are called `p14-b-v5-…`, and no job stops another one.

## 3. Setup, once

**Code.** The branch exists on the laptop only. It travels as a file (39 MB with the submodule), so nothing has to be pushed. On the laptop, in PowerShell, from the root of the clone; replace `<…>`:

```powershell
$env:RUCHE = "<login>@ruche.mesocentre.universite-paris-saclay.fr"; $env:RUCHE_STATE = "/workdir/<login>/p14-b/state"
.\jobs\research\b\v5\transfer.ps1 code ..\state-b\transfer
```

Then on the login node:

```bash
export P14_STATE=$WORKDIR/p14-b/state && cd $WORKDIR/p14-b
git clone --branch step-21-b-v5 $P14_STATE/p14-b-code.bundle repo && cd repo
git submodule init external/HMM-model && git config submodule.external/HMM-model.url $P14_STATE/p14-b-submodule.bundle
git -c protocol.file.allow=always submodule update external/HMM-model       # ends with af87d7f

module load anaconda3/2023.09-0/none-none
conda create -y -n p14-b python=3.11          # a new environment; `conda init` is not needed
source activate p14-b
python -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-cache-dir -r envs/research/b/requirements-ruche.txt
```

**Pretrained encoders** (Mantis-8M, DINOv2-small, Qwen3-Embedding-0.6B), at pinned revisions and compared with their SHA-256:

```bash
source jobs/research/b/v5/env.sh
python -B -m scripts.research.b.fetch_encoders        # must print three lines that begin with "fine"
```

**Recordings.** The archive holds exactly the files that the loaders open (1.9 GB). It was made with `scripts/research/b/pack_for_ruche.py` and lies in `state-b/transfer` on the laptop. In the same PowerShell:

```powershell
.\jobs\research\b\v5\transfer.ps1 send ..\state-b\transfer
```

Then on the login node, a comparison of every file:

```bash
python -B -m scripts.research.b.pack_for_ruche --check $P14_STATE
```

## 4. Checks and tokens

```bash
python3 -B jobs/research/b/v5/validate.py             # reads the job files, starts nothing
sbatch jobs/research/b/v5/check.sbatch                # GPU against CPU, all V5 tests, a tiny campaign from the first fit to the report
sbatch jobs/research/b/tokens.sbatch                  # native tokens of all recordings, once for all campaigns
```

`check` has to end with `finished`. If it does not, nothing else is submitted. `tokens` can be submitted again after an interruption and goes on with the first missing file. Then:

```bash
C=configs/research/b/v5/full.yaml OUT=$P14_STATE/v5
python -B -m wp13_evidence.run --config $C --stage preflight --out $OUT
```

It ends with an empty list of `problems`, or says what is missing.

## 5. Measure

```bash
sbatch jobs/research/b/v5/profile.sbatch
```

It runs the real networks on the real recordings for a few updates, one kind of fit after the other, and then 1, 2, 3, 4, 6 and 8 copies of one fit at the same time. This is done twice, without and with the NVIDIA Multi-Process Service (MPS). Two files result: `$OUT/b-v5-profile.json` and `$OUT/b-v5-profile-mps.json`. Read in both:

| Entry | Meaning | Goes to `configs/research/b/v5/hardware.yaml` |
|---|---|---|
| `together` | updates per second of k fits at once, relative to one alone | – |
| `workers` | the k with the largest value | `workers` |
| `reserve_gb` | largest memory that was seen per size, plus a quarter | `reserve_gb` |

Take the file with the larger best value of `together`, and copy its two entries. `hardware.yaml` is outside the digest of the campaign except for `amp`, so this changes no result. Commit the change: the code of a list includes the package, not the configuration, but the record should show the values that were used.

## 6. List and cost

```bash
P=$OUT/b-v5-profile-mps.json                          # or the one without MPS
python -B -m wp13_evidence.run --config $C --stage manifest --out $OUT
python3 -B jobs/research/b/v5/validate.py --list $OUT/jobs.jsonl
for w in 0 1 2 3; do python -B -m wp13_evidence.run --config $C --stage cost --manifest $OUT/jobs.jsonl --profile $P --wave $w; done
```

`cost` gives hours alone on a GPU per stage and wave, and hours on the wall for the GPUs and workers of `hardware.yaml`. The lower number assumes that every fit stops as soon as its patience allows, the upper one that every fit uses all its epochs. A kind of fit that was never measured is listed as `NOT COUNTED`. `--wave w` includes the waves before it.

**This is the moment to ask for approval**, with the printed hours. If wave 0 alone exceeds the budget, the order of cuts is: the robustness scenarios, then `v5-large`. The folds and seeds of the registered comparison stay.

## 7. Start

```bash
bash jobs/research/b/v5/submit.sh $C $OUT/jobs.jsonl --gpus 4 --rounds 2 --wave 0 --profile $P --mps            # prints
bash jobs/research/b/v5/submit.sh $C $OUT/jobs.jsonl --gpus 4 --rounds 2 --wave 0 --profile $P --mps --submit   # submits
```

Leave out `--mps` if the profile without it was better. `--rounds` is the number of 24 h arrays in a row: the hours of `cost` divided by 24, rounded up, plus one. A round that finds nothing to do ends after a minute. The last job of the chain seals, scores and writes the tables on `cpu_med`.

After wave 0 has been reported, the same command with `--wave 1`, then `--wave 2`, then `--wave 3`. For wave 4 (teachers without one data set), leave `--wave` out.

### Why the GPUs stay busy

| Measure | Effect |
|---|---|
| One farm per GPU instead of one job per fit | no queueing between fits; a fit starts seconds after another ends |
| Several fits share a GPU | small networks (batches of 32 queries) do not fill an A100 alone; the profile finds the best number |
| Memory is promised, not guessed | a fit starts only if its measured need still fits; one that runs out is repeated once or twice with twice the promise, its neighbours go on |
| Longest remaining chain first, wave before wave | no GPU waits at the end for one long chain |
| Four farms share one list | claims are files; a farm that dies loses its claims after ten minutes |
| Data and tokens on the disk of the node | no small random reads over the network |
| Pretrained encoders run once | fits read their tokens; only the three arms `v5-native-…`, which train the end of these encoders, and the explanations read the recordings again |
| Every state is saved | five minutes before the end of a job all running fits save themselves; the next round goes on from there |
| Finished work is found by its identity | a longer list, another seed or another partition of the same campaign repeats nothing |
| An idle farm ends | after 15 minutes without a fit that could start, the GPU is given back |

Precision stays as registered: bf16 for the networks, double precision for likelihoods, quantiles and survival differences.

## 8. Watch, and what to do

```bash
bash jobs/research/b/v5/status.sh $C $OUT/jobs.jsonl
```

It shows the jobs, a table of all rows by wave and stage, the use of the GPUs in the last hour, and logs with errors. It only reads files.

| What it says | Meaning | What to do |
|---|---|---|
| `waiting`, `later` | needs a fit that is not finished, or belongs to a later wave | nothing |
| `failed`, kind `oom` | out of memory three times | raise `reserve_gb` for its size, forget the failure as below, submit again |
| `failed`, kind `device` or `BAD GPU NODE` in a log | the node is broken | submit again with `submit.sh … --exclude <node>` |
| `failed`, kind `code` | an error in the program; it is not tried again | read `$OUT/b-v5/farm/logs/<run>.log`, correct it, write a new list (finished fits keep their place only if the code digest is the same) |
| `blocked` | stands on something that failed | repairs itself after the cause is gone |
| `unsupported` | the data have no answer, for example no complete life for `life-matching` | nothing: the seal and the report name it with its reason |
| GPU use below 60 % with all workers running | too few fits at once, or slow reading | look at the memory column; raise `workers` for the next round |

To forget old failures after their cause was removed (files only, so the login node may do it), and then submit again as in section 7:

```bash
python -B -m wp13_evidence.run --config $C --stage status --manifest $OUT/jobs.jsonl --retry
```

**Never change the code during a wave.** The digest of the code is part of every run, a list refuses other code, and a new list would start from the beginning. Keep a second clone for work on the code. A later version arrives with `transfer.ps1 code` again, then `git pull --rebase` in the clone, which keeps the commit of section 5.

One fit alone, for example to look at it: `--stage train --row <number or run ID> --stop-after 1`. The same command without `--stop-after` goes on.

## 9. The other campaigns

The same three steps, each with its own configuration. They share data, tokens and the measured profile; `cost` counts what it knows and names the rest.

```bash
for n in synthetic-task synthetic-redundant synthetic-xor synthetic-null transfer setting device; do
  python -B -m wp13_evidence.run --config configs/research/b/v5/$n.yaml --stage manifest --out $P14_STATE/v5-$n
  bash jobs/research/b/v5/submit.sh configs/research/b/v5/$n.yaml $P14_STATE/v5-$n/jobs.jsonl --gpus 4 --rounds 2 --wave 0 --profile $P --mps
done
```

This only prints. Only one farm array can be queued at a time (`submit.sh` refuses a second one), because four GPUs are the limit of a user.

Suggested order: **recovery first** – if the method does not find a value that is known, the main campaign cannot be interpreted. It needs no recordings and is small. Then main wave 0, transfer, main wave 1, setting and device, the remaining waves.

## 10. Results back to the laptop

```bash
python -B -m scripts.research.b.collect_results --list $OUT/jobs.jsonl --out $P14_STATE/results           # on the login node; it only reads and packs
```

```powershell
.\jobs\research\b\v5\transfer.ps1 fetch D:\<new folder>                  # -Campaign b-v5-transfer for another campaign
```

The second command copies the archive, unpacks it into a new folder and compares every file with its SHA-256. It never writes over older results. The archive has the list, the tables, the scores with the losses of every view and every realized gain, status and history of each fit, the audits, the use of the GPUs and the failures. The sealed forecasts are added with `--seals`; the weights stay on the cluster.

The tables are in `b-v5/report-…/`. Start with `summary.md`; then

| Table | Content |
|---|---|
| `hypotheses.csv`, `comparisons.csv` | V5-H1 to H7; every arm against the one it was registered against, with interval, sign-flip test, Holm, and the influence of single assets |
| `overview.csv`, `per_asset.csv` | losses and readable errors; T10 is marked as exploratory |
| `robustness.csv`, `ages.csv` | outages, delays, noise, blur, silent sensors; worth of an old release |
| `gains.csv`, `exceedance.csv`, `pairs.csv`, `sources.csv`, `regimes.csv`, `conflicts.csv` | how well a gain is foretold, by task, horizon and source; interactions; one observation for two tasks |
| `routing.csv`, `access.csv`, `experts.csv` | regret against ordinary attention and against hindsight; selection of sources at equal access; use of the experts |
| `transfer.csv`, `probes.csv`, `unknown.csv` | loss by budget and way, regret against learning from the support alone; frozen states; a fault class that nobody showed |
| `explanations.csv`, `agreement.csv` | what a forecast stood on: the change after one region of a recording was deleted, against random deletions of the same size; do two seeds name the same source and the same regions. The single records are in `b-v5/explain/<run>/records.jsonl` and `regions.jsonl` |
| `recovery.csv` | synthetic worlds: true, realized and predicted gains side by side |
| `teachers.csv`, `audits.csv`, `fits.csv`, `failures.csv` | disagreement of the teachers; gradients of every part; time, memory and epochs; what failed or had no answer |

A report can be written again at any time, on the laptop as well: `--stage report --manifest <folder>/jobs.jsonl`. It reads scores, records and statuses, never a recording or a label.

## 11. If the A100 are not available

`hardware-v100.yaml` is for the partition `gpu`. A V100 has no bf16, so the campaign gets another digest and is a campaign of its own: copy `full.yaml`, change `name` and `include.hardware`, profile again, and submit with `--v100 --gpus 8`. Arms are never compared across two kinds of GPU.

## 12. Disk

The work folder has 500 GB. Checkpoints are the largest part; `du -sh $OUT/b-v5/*` shows them by stage. They are needed until the last wave is sealed, because later arms start from earlier steps. Nothing in this package deletes anything: what can go after the results have been fetched and compared is the owner's decision.
