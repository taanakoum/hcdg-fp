# Project 14, track A on Ruche: runbook (V4 with V3.1 as its control)

From the laptop to result tables you can open. One package goes up, one command installs it, two commands run the campaign, one archive comes back.

- **Part A** sets up once (about an hour, mostly copying).
- **Part B** runs the campaign: `start`, then `continue`.
- **Part C** covers watching, recovering, downloading and reading the results.

Blocks marked `bash` are typed **on Ruche** (SSH session). Blocks marked `powershell` are typed **on the laptop**.

**What runs here and what does not.** All evidence comes from the ten real tools, on Ruche. The laptop only checked that every module does what it should. Nothing was trained on
real tools there, so no result exists yet.

---

## Overview

| | |
|---|---|
| Question | Does the recorded history of a tool improve the forecast of its next 200, 400 and 800 s of wear, and of its remaining life? |
| Data | Nonastreda, ten tools; force, tool, chip and workpiece photos, and sentences made from them |
| Models | V4: 40 new arms, main arm `a43`. Control: V3.1 and its memory extension V3.2. Reference: the frozen Step 16 development results for future wear and remaining life |
| Campaign | four waves, 480 fits of V4 and 340 rows of the V3.1 control: all that the plan asks for, on real tools first, simulations of known truth last. A fifth wave with further seeds, arms and pairs is optional |
| Splits | one registered pair per forecast tool, trained on eight others, the outer tool sealed; the main arm also on the other 30 registered pairs, on which the earlier models were scored |
| Device | V100 (`gpu`, 8 cards at once, the default) or A100 (`gpua100`, 4 cards); processors for everything that needs no GPU |

### The path at a glance

```text
laptop       package (3 GB: code, submodule, raw data, weights, installer) ── scp ──> Ruche
Ruche once   bash install.sh                      checks digests, unpacks, builds the Python environment

Ruche run    submit.sh --submit start
  check ─> cache ─> lists ─┬─> pilot ─────────────┬─> wave 1 ─> forecasts of V3.1 ─> tables ─> archive
  gpu_test  GPU     cpu    └─> physical processes ┘    N GPUs    cpu                  cpu       cpu

Ruche run    submit.sh --submit continue
  physical processes ─> round 1 ─> round 2 ─> round 3        waves 2 to 4 on N GPUs; tables after every round, then the archive

laptop       scp the archive ─> verify ─> open v4/report/v4.md
```

### What earlier projects taught, and where it is applied

| Lesson | Applied in |
|---|---|
| `conda init` and `conda activate` edit `~/.bashrc`, which Ruche forbids | jobs call the Python of the environment by its full path |
| Jobs with `--export=NONE` start without `module` and without your variables | `v4/env.sh` reads `/etc/profile` and one settings file, `~/p14-a-site.sh` |
| Compute nodes are offline; a missing weight fails hours later | the weights travel in the package; every file is compared with its digest |
| A small fit leaves a GPU mostly idle | one row per processor side by side on each card; the pilot measures whether they fit and what they cost |
| Three GPU nodes failed (`ruche-gpu13`, `-gpu16`, `-gpu17`, all A100) | no job runs there ([bad_nodes.txt](../../../../jobs/research/a/v4/bad_nodes.txt)); every GPU job works its card hard for 20 s first, and one that finds a bad card writes the node down and goes to another |
| Results from different cards must not be compared | the partition of the first run is remembered; another one is refused |
| Interrupted work must resume, not restart | finished rows are skipped; the training state is stored every ten minutes and before the time limit |
| Old checkpoints were used after the code had changed | the digest of the source files is part of every checkpoint name |
| Windows line ends break bash | the code travels as a git bundle, never as copied files |
| Nothing on Ruche is backed up | section 11 |

---

# Part A: Set up Ruche (once)

## 1. Concepts in one minute

- **Login node**: where you arrive with SSH. Copy, install and submit there; never compute.
- **Job**: a script with resources, handed over with `sbatch`. It waits, runs alone and writes a log.
- **Partition**: a group of nodes with its own limits. Used here: `gpu_test` (V100, 1 h), `gpu` (V100, 24 h, 8 cards per user) or `gpua100` (A100, 24 h, 4 cards per user), `cpu_short` (1 h), `cpu_med` (4 h).
- **Array**: one script started as N numbered elements; here one element per card.
- **Dependency**: a job that waits for others. `afterok`: only if they succeeded; `afterany`: when they ended.
- **`$WORKDIR`** (`/workdir/<login>`, 500 GB): everything goes here. **`$HOME`** (50 GB): one small settings file.
- **Row**: one unit of work, for example "joint training of arm `a43`, tool T4 left out, seed 17". A **pool** is a job that works through a list of rows.

## 2. Laptop: the package

It exists already in `D:\Project14\p14-parallel\handoff-a\ruche`. After a change of the code, commit and make it again; data and weights are not packed twice:

```powershell
cd D:\Project14\p14-parallel\repo-a
$py = "D:\Project14\p14-parallel\state-a\venv\Scripts\python.exe"
git status --short                          # must print nothing
& $py -B -m scripts.research.a.package_ruche --out D:\Project14\p14-parallel\handoff-a\ruche
```

| File | Holds |
|---|---|
| `p14-a.bundle` | the code, branch `step-20-a-neural-generative` with its history |
| `hmm-model.bundle` | the read-only submodule at `af87d7f`, so no GitHub key is needed on Ruche |
| `nonastreda.tar` | raw recordings and wear readings (1.3 GB) |
| `weights.tar` | Mantis-8M, DINOv2-small, Qwen3-Embedding-0.6B (1.3 GB) |
| `install.sh`, `RUCHE_RUNBOOK.md`, `SHA256SUMS` | installer, this page, digests |

## 3. Connect and copy

Define both variables in every new PowerShell window:

```powershell
$RucheLogin = "your-ruche-login"
$Ruche = "$RucheLogin@ruche.mesocentre.universite-paris-saclay.fr"
ssh $Ruche "mkdir -p /workdir/$RucheLogin/p14-a/package"
scp D:\Project14\p14-parallel\handoff-a\ruche\* "${Ruche}:/workdir/$RucheLogin/p14-a/package/"
ssh $Ruche
```

At 20 Mbit/s the copy takes about 20 minutes. If it breaks off, send the last command again.

## 4. Install

```bash
export WORKDIR="${WORKDIR:-/workdir/$USER}"
cd "$WORKDIR/p14-a/package"
bash install.sh
```

It can be started again at any time; what is done already is left alone.

| Step | Does | Must print |
|---|---|---|
| 1 | compares every file with `SHA256SUMS` | `every file is as it was packed` |
| 2 | code and submodule into `p14-a/repo` | `code <commit>, HMM-model af87d7f...` |
| 3 | raw data into `p14-a/data/raw/nonastreda` | the number of files |
| 4 | weights into `p14-a/weights` | the number of files |
| 5 | own Python 3.11 in `p14-a/env`, packages of `requirements-linux.lock` | `torch 2.7.1+cu118 built for CUDA 11.8` |
| 6 | settings in `~/p14-a-site.sh`, opens every input once | three lines `weights ...`, `"problems": []`, then `INSTALLED` |

| On Ruche | Holds |
|---|---|
| `$WORKDIR/p14-a/repo` | code. Do not edit it there: jobs refuse a changed checkout |
| `$WORKDIR/p14-a/env` | Python (about 6 GB). The `p14` environment of WP09 is neither used nor changed |
| `$WORKDIR/p14-a/state` | everything that is written: features, checkpoints, forecasts, scores, logs, archive |

| Message | Do |
|---|---|
| `package: FAILED` in step 1 | that file was damaged on the way; copy it again |
| `module: ... unable to locate` | `module avail anaconda`, then `CONDA_MODULE=<name> bash install.sh` |
| pip finds no version of a package | stop and note the package. Do not loosen the lock by hand |
| home quota is full | `ruche-quota`; the installation itself writes to `$WORKDIR` only |

If your project has to be named for `sbatch`, set `P14_ACCOUNT` in `~/p14-a-site.sh`.

---

# Part B: Run

## 5. Two commands

Read first, then send. Without `--submit` the script only prints.

```bash
cd "$WORKDIR/p14-a/repo"
bash jobs/research/a/v4/submit.sh start                     # prints every sbatch command
bash jobs/research/a/v4/submit.sh --submit start            # checks, features, lists, pilot, then wave 1 with its tables
bash jobs/research/a/v4/submit.sh --submit continue         # waves 2 to 4; may be sent at once, it lines up behind `start`
```

Send `continue` at once, or look at the hours in the log of the pilot and the tables of wave 1 first. The order of the work is fixed in the lists and reads no result.

| Option | Meaning | Default |
|---|---|---|
| `--partition gpu` or `gpua100` | V100 or A100. Fixed for the whole comparison once submitted | `gpu` |
| `--cards N` | cards at the same time | all that one user gets: 8 V100 or 4 A100 |
| `--rounds N` | how many rounds of 24-hour GPU jobs are lined up. A round with nothing left to do ends at once | 3 |

You can log out: Slurm keeps the chain. The job numbers are in `$WORKDIR/p14-a/state/logs/sent-*.txt`.

### Every job, in order

| Job | Partition | Waits for | Does |
|---|---|---|---|
| `check` | `gpu_test`, 1 h limit | | GPU sound? Processor and GPU equal in double precision? A small complete run on made-up tools |
| `cache` | GPU, 6 h | check | outputs of the frozen encoders for every recording, clean, with noise and shifted |
| `lists` | `cpu_short` | cache | all job lists of this commit, and a check of them |
| `pilot` | 2 GPUs, 4 h | lists | how many rows per card and how much memory each may keep; one card without MPS, one with it; prints the estimated hours of every wave |
| `physics-1`, `physics-2` | `cpu_med`, 40 processors | lists | the physical wear processes under wave 1, then those of waves 2 to 4 |
| `wave1` | N GPUs, 24 h | physics-1, pilot | readers, training, forecasts and audits of wave 1; rows of waves 2 to 4 in the places it leaves empty. Ends with wave 1 |
| `forecasts-v31-wave1` | `cpu_med` | wave1 | forecasts of the V3.1 control on the same tools |
| `score`, `pack` | `cpu_med`, `cpu_short` | the forecasts | joins sealed forecasts with the outcomes, writes the tables (loads no model); one archive with digests |
| with `continue`: `physics` | `cpu_med` | the queue | physical processes still missing |
| `rows-1` to `rows-3`, `forecasts-v31-1` to `-3`, `score-1`, `score-2` | GPUs, `cpu_med` | each other | what is left of waves 2 to 4, tables after every round |

If `check`, `cache`, `lists` or `pilot` fails, the jobs that need it are cancelled or end within minutes. See section 8.

### What the waves answer

| Wave | Rows of V4 | Holds | Answers |
|---:|---:|---|---|
| 1 | 318 | main arm `a43`, the control without rate evidence, `a41`, `a42`, V3.1, V3.1 without rate evidence (`level_only`), V3.2; one pair per tool, seed 17 | **H1 to H3, H5** with one seed: does the past help at equal present wear, is the neural process better, does it reach the life? |
| 2 | 901 | the same with seeds 43 and 101; the main arm on the other 30 registered pairs | how much depends on the seed; comparison with step 9 and Step 16 on their own pairs |
| 3 | 2,071 | every circumstance of the main arm, the same for the control without rate evidence; V3.1 under the same masks, outages, delays and clocks; the law without jumps with its other two seeds; numerics of the laws and of every required inference; exchange of rate readings in V3.1; then the 18 other arms that the plan requires (II.7), last the end-to-end route | **H4, H6 to H8, H10 to H12:** which part earns its place, rivals, bad data |
| 4 | 1,080 | the 13 comparisons that II.2 to II.6 name besides (memory without noise, other guides, bounds, rate heads, meshes, tilted increments, Student-t, long step, other imputers, support adapter); three arms that lose one part each (branches, self-supervision, lasting error); five arms of V3.1; 25 reverse steps; then the made-up tools of known truth | **H5, H9, H12** and the null control of H1: may a gain from the past be believed, are jumps found where there are some? |
| 5, optional | 31,592 | first seeds 43 and 101 of the arms of waves 3 and 4, then the other arms and all further pairs | how firm the answers are |

Transfer between tools is trained inside the joint stage (`cross_tool`). Transfer between data sets needs a second set of recordings with the same wear definition, which does not exist here ([DECISIONS.md](DECISIONS.md), D15), so no job is called transfer.

Each wave can be read alone; its page says what is missing. The first four are the campaign. The fifth is many times their work and never starts by itself:

```bash
bash jobs/research/a/v4/submit.sh --submit --rounds 6 extend
```

Its rows come in order, so it may be stopped at any time: what is done first are the two other seeds of every comparison that the plan names (III.2). Without it a single change is judged by ten tools
and one seed, and the page says so.

### How the cards stay busy

| Measure | Why |
|---|---|
| one row per processor side by side, in processes that stay alive | the networks are small: starting a kernel takes as long as running it, so one process leaves most of the card idle, and processors set the pace |
| V100, 8 cards | 80 processors in all, against 32 on 4 A100; and no V100 node has failed so far |
| fewer and larger kernels in the model code | the same numbers to 12 digits. On the laptop card an update of the proposal stage takes 8 to 11 s instead of 36 s, one of the joint stage 27 s instead of 53 s ([DECISIONS.md](DECISIONS.md), D37) |
| the pilot tries three ways to hold the activations, with and without MPS | recomputing saves memory and costs time; it takes the fastest that leaves a tenth of the memory free |
| MPS only if it is at least 5% faster | processes that share a card through MPS also share its faults. If all of them lose the card at once, the job tests it and goes on without MPS |
| wave 1 is filled up with rows of waves 2 to 4 | alone it has too few rows at a time for all cards. Its own rows always go first, and its tables do not wait for the others |
| within a block of a wave, the row with the longest chain behind it goes first | no card waits for one last chain at the end |
| features are copied to the local disk of the node | many small reads never reach the shared file system |
| physics, V3.1 forecasts, scores and tables run on processors | they would hold a GPU without using it |
| a pool without a ready row for 20 minutes ends | the card is given back |

A row that runs out of memory runs again in the same process and keeps less in memory. Fewer particles, draws or folds inside a fit are never used to save time. What is saved are repetitions: other arms run with one seed and one pair per tool.

## 6. Other commands

```bash
bash jobs/research/a/v4/submit.sh --submit setup                 # check, cache, lists, pilot and nothing else
bash jobs/research/a/v4/submit.sh --submit wave1                 # after the pilot
bash jobs/research/a/v4/submit.sh --submit more                  # one more round for waves 1 to 4, then tables and archive
bash jobs/research/a/v4/submit.sh --submit score                 # tables and archive of what is finished now
```

`setup` shows the estimated hours before the long part, and helps to choose between V100 and A100.

---

# Part C: Watch, recover, download

## 7. Watch

```bash
squeue -u "$USER"                                                 # PD waits, R runs, (Dependency) waits for an earlier job
cd "$WORKDIR/p14-a/repo" && source jobs/research/a/v4/env.sh      # once per session: gives py, $V4, $LISTS, $P14_STATE

tail -n 15 "$P14_STATE"/logs/p14-a-v4-pilot-*.out                 # rows per card, estimated hours
py -m wp12_research.run --config "$V4" --stage status --manifest "$LISTS/wave1.jsonl,$LISTS/wave2.jsonl,$LISTS/wave3.jsonl,$LISTS/wave4.jsonl"
tail -n 20 "$P14_STATE"/logs/p14-a-v4-gpu-*.out                   # what the pools say
tail -n 3 "$P14_STATE"/pools/*/gpu.csv                            # use and memory of each card, every 30 s
```

`status` counts the rows of every stage, names each failed one with its reason, and says how many rows wait for it.

## 8. Problems

| You see | Meaning | Do |
|---|---|---|
| jobs disappear after `check`, `cache`, `lists` or `pilot` | that job failed; those that need it were cancelled | `tail -n 40` its log in `$P14_STATE/logs`; `scancel -u "$USER"` only if no other project of yours is in the queue, else by number; repair; send `start` again. What is done is skipped |
| `BAD GPU NODE: ruche-gpuNN` | the card failed its test or died under load | nothing: the node is written to `$P14_STATE/bad_nodes.txt`, waiting jobs are kept away from it, and the job goes to another node, up to three times |
| ... `This job is not sent again by itself` | a fourth node failed, or Slurm refused the change | `submit.sh --submit more`. To leave out a node yourself: `export P14_BAD_NODES=ruche-gpuNN` in `~/p14-a-site.sh`; it adds to the list |
| a job in state `JobHeldUser` | it waits for the small job `p14-a-v4-again`, which sends it to another node | nothing; after half an hour `scontrol release <number>` |
| `Jobs of track A are waiting or running already` | protection against a double chain | wait, or use `continue` or `more` |
| `Stopped. These jobs are in the queue ...` | `sbatch` refused in the middle, for example at a queue limit | the listed jobs are valid; send the rest later with `more` |
| pending with `QOSMaxGRESPerUser` | your cards are all in use | wait, or fewer `--cards` |
| rows are left after the last round | not enough time | `submit.sh --submit more`, as often as needed |
| a worker ran out of GPU memory | the row runs again and keeps less in memory; if that fails too it goes back into the list, and its place rests for half an hour | nothing; if `short_of_memory` in `pools/*/summary.json` is often above 0, run the pilot again |
| one process loses the card or the disk | its row goes back into the list; the pool goes on | nothing |
| `FAILED ... NumericsError` in `status` | a real failure of an arm | leave it. It is reported as a failed row; no setting is changed to make it pass |
| `stuck` in `status` | its process died | nothing; the next pool takes the row after 15 minutes |
| `the checkout has uncommitted changes` | a file was edited on Ruche | `git status`; bring the change through the laptop |
| `was made from other settings of ...`, `rows of another commit` | new code, old lists | `submit.sh --submit setup` |
| `weights_missing`, `weights_differ` | incomplete or other weights | `bash install.sh` again |
| `Disk quota exceeded` | `$WORKDIR` is full | `ruche-quota`; ask before deleting anything |

After a code change, make the package again (section 2), transfer the updated checksum file and every changed file listed in it, then run `bash install.sh --no-environment`, then `submit.sh --submit start`.
Stages whose own code did not change are found again and not computed twice.

A job sent by hand always gets `--output="$P14_STATE/logs/%x-%j.out"`. Without it Slurm writes its log into the checkout, and the next job stops there.

## 9. Bring the results home

The last job writes `state/v4/packed/p14-a-v4-<commit>-<time>.tar.gz` with a digest beside it. On the laptop:

```powershell
cd D:\Project14\p14-parallel\state-a
mkdir from-ruche -Force | Out-Null
scp "${Ruche}:/workdir/$RucheLogin/p14-a/state/v4/packed/p14-a-v4-*.tar.gz*" from-ruche\
dir from-ruche                                                    # note the name of the newest archive

cd D:\Project14\p14-parallel\repo-a
$py = "D:\Project14\p14-parallel\state-a\venv\Scripts\python.exe"
$name = "p14-a-v4-..."                                            # without .tar.gz
& $py -B -m scripts.research.a.pack_results --verify "..\state-a\from-ruche\$name.tar.gz" --unpack "..\state-a\from-ruche\$name"
```

It must print `every file is as it was packed`. A damaged archive is refused.

| In the unpacked folder | Holds |
|---|---|
| `v4/report/v4.md` | **start here:** all tables as one page |
| `v4/report/v4.json` | the same with every detail |
| `v4/report/tables/*.csv` | `arms`, `scores`, `comparisons`, `per_tool`, `overlap`: for a paper or a spreadsheet |
| `v4/report/wave1/` to `wave3/` | the same page for the first waves alone. `v4/report/v31/` holds the tables of V3.1 by itself: its own question, with and without rate evidence, and the decisions made with its forecasts |
| `runs/<row>/` | per row: `row.json` (what it was), `status.json`, `fit.json` (training, checkpoints, hardware, seconds), `scores/` |
| `pools/`, `v4/pilot/` | use of the cards, how every job ended (`slurm.txt`); the pilot |
| `manifest.json` | commit, number of finished and failed rows, digest of every file |

Checkpoints and sealed forecasts stay on Ruche, because they are large. If you want them:

```bash
sbatch --output="$P14_STATE/logs/%x-%j.out" jobs/research/a/v4/pack.sbatch --seals          # forecasts, so that scores can be computed again
sbatch --output="$P14_STATE/logs/%x-%j.out" jobs/research/a/v4/pack.sbatch --weights a43    # the weights of one arm
```

## 10. Read the results

Read `v4.md` from top to bottom. The order is on purpose:

1. **What is missing**, then **what can be asked:** how many queries have a wear reading near each horizon.
2. **Audits**, and after `extend` **known truth:** if made-up tools without any effect of the past show a gain, H1 is not believed on real tools. If the other world shows no gain, a missing gain on real tools says nothing.
3. **Main arm against its laws and predecessors**, then **from the same present wear**. Improvement is control minus candidate, so positive is better. It counts if the 95% interval lies above 0.
4. **One change at a time:** negative means that taking the part away made the model worse, so the part earns its place.
5. **Other circumstances, overlap, numerics, cost and failures.**

What decides each hypothesis was fixed before any score: [PROTOCOL.md](PROTOCOL.md). Everything on these ten tools is exploratory; they have been scored many times.

The tables can be made again from the scores, without the cluster:

```powershell
$env:PYTHONPATH = "."
$env:P14_STATE = "D:\Project14\p14-parallel\state-a\from-ruche\$name"
$L = "$env:P14_STATE\lists"
& $py -B -m wp12_research.run --config configs/research/a/v4/full.yaml --stage report --manifest "$L\wave1.jsonl,$L\wave2.jsonl,$L\wave3.jsonl,$L\wave4.jsonl,$L\v31\wave1.jsonl,$L\v31\wave2.jsonl,$L\v31\wave3.jsonl,$L\v31\wave4.jsonl" --out "$env:P14_STATE\again"
```

One table in Python:

```python
import pandas as pd
t = pd.read_csv("v4/report/tables/comparisons.csv")
print(t[t.family == "main"][["control", "candidate", "scenario", "score", "improvement", "low", "high", "improved", "tools", "holm_p"]])
```

Numbers enter the project's logs only from these files, with the commit in `manifest.json`.

## 11. Keep or remove

Nothing on Ruche is backed up. Before anything is deleted there: the archive is verified on the laptop, and the weights of `a43` are fetched. Checkpoints are in
`$WORKDIR/p14-a/state/checkpoints`; `du -sh "$WORKDIR"/p14-a/*` shows sizes. The package folder can go once the installation works.

## 12. Not known until the first jobs

| Open | Answered by |
|---|---|
| hours of every wave, rows per card, memory | the pilot |
| does MPS start in a job here? | the pilot goes on without it and says so |
| may a job change the nodes of a waiting job here (`scontrol update ... ExcNodeList`, `requeuehold`)? | the first bad node, if there is one. Refused, the job ends with the line that says what to send |
| does the lock install as it was resolved? | `install.sh`, step 5 |
| is there a limit on waiting jobs below the elements of the chain? | `sbatch`; the script then lists what was accepted |

Limits used by the scripts, from the [partition guide](https://mesocentre.pages.centralesupelec.fr/user_doc/ruche/07_slurm_partitions_description/): `gpu` V100 32 GB, 24 h, 8 GPUs per user, 10 processors
per GPU; `gpua100` A100 40 GB, 24 h, 4 GPUs per user, 8 processors per GPU; `gpu_test` 1 h; `cpu_short` 1 h; `cpu_med` 4 h.
