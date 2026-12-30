# Project 14, track A on Ruche: runbook (V4 with V3.1 as its control)

From the laptop to result tables you can open. One package goes up, one command installs it, one command submits everything, one archive comes back.

- **Part A** sets up once (about an hour, mostly copying).
- **Part B** runs everything with one command.
- **Part C** covers watching, recovering, downloading and reading the results.

Blocks marked `bash` are typed **on Ruche** (SSH session). Blocks marked `powershell` are typed **on the laptop**.

**Local rehearsal, 29 December 2026.** The offline installer and submission dry run were exercised on the laptop. The Ruche pilot measures throughput and memory on the selected partition.

---

## Overview

| | |
|---|---|
| Question | Does the recorded history of a tool improve the forecast of its next 200, 400 and 800 s of wear, and of its remaining life? |
| Data | Nonastreda, ten tools; force, tool, chip and workpiece photos, and sentences made from them |
| Models | V4: 40 new arms, main arm `a43`. Control: V3.1 and its memory extension V3.2. Reference: the frozen Step 16 development results for future wear and remaining life |
| Rows | V4: 1,152 upstream, 14,850 first tier, 18,960 second tier. V3.1: 7,858 |
| Splits | 40 registered historical inner fold/tool pairs; eight training tools per pair and a sealed outer tool |
| Device | V100 (`gpu`, up to 8 cards) or A100 (`gpua100`, up to 4 cards); processors for everything that needs no GPU |

### The path at a glance

```text
laptop       package (3 GB: code, submodule, raw data, weights, installer) ── scp ──> Ruche
Ruche once   bash install.sh                      checks digests, unpacks, builds the Python environment
Ruche run    bash jobs/research/a/v4/submit.sh --submit all

  check ─> cache ─> lists ─┬─> pilot ──────────────┬─> readers ─> round 1 ─> round 2 ─> round 3 ─> studies ─> scores ─> archive
  gpu_test  GPU     cpu     └─> physical processes ─┘   N GPUs     N GPUs + processors               cpu        cpu       cpu

laptop       scp the archive ─> verify ─> open v4/report/v4.md
```

### What earlier projects taught, and where it is applied

| Lesson | Applied in |
|---|---|
| `conda init` and `conda activate` edit `~/.bashrc`, which Ruche forbids | jobs call the Python of the environment by its full path |
| Jobs with `--export=NONE` start without `module` and without your variables | `v4/env.sh` reads `/etc/profile` and one settings file, `~/p14-a-site.sh` |
| Compute nodes are offline; a missing weight fails hours later | the weights travel in the package; every file is compared with its digest |
| A small fit leaves a GPU mostly idle | several rows side by side on each card; the pilot measures how many |
| A GPU node can be broken | every GPU job tests CUDA first and stops with `BAD GPU NODE: <node>` |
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

It exists already in `D:\Project14\p14-parallel\handoff-a\ruche-repair`. After a change of the code, commit and make it again; data and weights are not packed twice:

```powershell
cd D:\Project14\p14-parallel\repo-a-ruche-repair
$py = "D:\Project14\p14-parallel\state-a\venv\Scripts\python.exe"
git status --short                          # must print nothing
& $py -B -m scripts.research.a.package_ruche --out D:\Project14\p14-parallel\handoff-a\ruche-repair
```

| File | Holds |
|---|---|
| `p14-a.bundle` | the code, branch `repair/a-v4-ruche-plan` with its history |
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
scp D:\Project14\p14-parallel\handoff-a\ruche-repair\* "${Ruche}:/workdir/$RucheLogin/p14-a/package/"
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

## 5. One command

Read first, then send. Without `--submit` the script only prints.

```bash
cd "$WORKDIR/p14-a/repo"
bash jobs/research/a/v4/submit.sh all                       # prints every sbatch command
bash jobs/research/a/v4/submit.sh --submit all              # submits the whole chain
```

| Option | Meaning | Default |
|---|---|---|
| `--partition gpu` or `gpua100` | V100 or A100. Fixed for the whole comparison once submitted | `gpu` |
| `--cards N` | cards at the same time; at most 8 V100 or 4 A100 | 4 |
| `--rounds N` | how many rounds of 24-hour GPU jobs are lined up. A round with nothing left to do ends at once | 3 |

You can log out: Slurm keeps the chain. The job numbers are in `$WORKDIR/p14-a/state/logs/sent-*.txt`.

### Every job, in order

| Job | Partition | Waits for | Does |
|---|---|---|---|
| `check` | `gpu_test`, 1 h limit | | GPU sound? Processor and GPU equal in double precision? A small complete run on made-up tools |
| `cache` | GPU, 6 h | check | outputs of the frozen encoders for every recording, clean, with noise and shifted |
| `lists` | `cpu_short` | cache | all job lists of this commit, and a check of them |
| `pilot` | GPU, 4 h | lists | how many rows per card, with or without MPS; prints the estimated hours of everything |
| `physics` | 2 × `cpu_med`, 40 processors | lists | 517 physical wear processes |
| `readers` | N GPUs, 24 h | physics, pilot | 677 networks that turn a recording into a wear reading |
| `rows-1` to `rows-3` | N GPUs, 24 h each | readers, then each other | all rows of V4: four training stages, forecasts, audits, studies |
| `forecasts-v31-1` to `-3` | 4 × `cpu_med` | the same | forecasts of the V3.1 control |
| `studies`, `studies-2` | `cpu_med` | last round | made-up worlds with a known truth, six studies of V3.1 |
| `score` | `cpu_med` | studies | joins sealed forecasts with the outcomes, writes all tables. Loads no model |
| `pack` | `cpu_short` | score | one archive with digests |

If `check`, `cache`, `lists` or `pilot` fails, the jobs that need it are cancelled or end within minutes. See section 8.

### What the rows answer

| | Rows | Answers |
|---:|---|---|
| 1 | upstream: physical processes and readers | nothing by itself; every arm stands on them |
| 2 | main arm `a43` and the control without rate evidence, seeds 17, 43, 101 | **H1:** does the past help at equal present wear? |
| 3 | `a41`, `a42`, `a43_continuous`, V3.1, V3.2 | **H2 to H5:** is the neural process better, does it reach the life, do jumps and memory help? |
| 4 | every other arm with seed 17: one part taken away or exchanged | **H6 to H12:** relations, proposal, observation law, gradients into the encoders, rivals, calibration |
| 5 | circumstances: missing sources, outages, noise, wrong clocks, delays | how the main arm behaves when data are bad |
| 6 | gradient audits, convergence, step length, known truth | may the answers be believed? |
| 7 | second tier: the other arms with seeds 43 and 101 | how much depends on the seed |

Lines 1 to 6 are the first tier. It goes first and is useful alone: if the time ends early, it answers every question with at least one seed. The second tier starts only
where the first leaves a card idle. Within a tier the row with the longest chain behind it goes first.

### How the cards stay busy

| Measure | Why |
|---|---|
| several rows side by side, in processes that stay alive | the networks are small; one process leaves most of the card idle |
| their number comes from the pilot | the smallest within 5% of the best throughput that leaves a tenth of the memory free |
| MPS only if it is at least 5% faster | processes that share a card through MPS also share its faults |
| within a tier, the row with the longest chain behind it goes first | no card waits for one last chain at the end |
| features are copied to the local disk of the node | many small reads never reach the shared file system |
| physics, V3.1 forecasts, scores and tables run on processors | they would hold a GPU without using it |
| a pool without a ready row for 20 minutes ends | the card is given back |

Not done to save time: fewer particles, draws, seeds, folds or arms.

## 6. Step by step instead of all at once

```bash
bash jobs/research/a/v4/submit.sh --submit setup                 # check, cache, lists, pilot
bash jobs/research/a/v4/submit.sh --submit --cards 4 run         # after the pilot: physics, readers, rounds, scores, archive
bash jobs/research/a/v4/submit.sh --submit studies               # when the V3.1 forecasts are finished
bash jobs/research/a/v4/submit.sh --submit --cards 4 more        # one more round, then scores and archive
bash jobs/research/a/v4/submit.sh --submit score                 # tables and archive of what is finished now
```

Use this if you want to see the estimated hours before the long part, or to choose between V100 and A100 by the pilot.

---

# Part C: Watch, recover, download

## 7. Watch

```bash
squeue -u "$USER"                                                 # PD waits, R runs, (Dependency) waits for an earlier job
cd "$WORKDIR/p14-a/repo" && source jobs/research/a/v4/env.sh      # once per session: gives py, $V4, $LISTS, $P14_STATE

tail -n 15 "$P14_STATE"/logs/p14-a-v4-pilot-*.out                 # rows per card, estimated hours
py -m wp12_research.run --config "$V4" --stage status --manifest "$LISTS/upstream.jsonl,$LISTS/tier1.jsonl,$LISTS/tier2.jsonl"
tail -n 20 "$P14_STATE"/logs/p14-a-v4-gpu-*.out                   # what the pools say
tail -n 3 "$P14_STATE"/pools/*/gpu.csv                            # use and memory of each card, every 30 s
```

`status` counts the rows of every stage, names each failed one with its reason, and says how many rows wait for it.

## 8. Problems

| You see | Meaning | Do |
|---|---|---|
| jobs disappear after `check`, `cache`, `lists` or `pilot` | that job failed; those that need it were cancelled | `tail -n 40` its log in `$P14_STATE/logs`; `scancel -u "$USER"` only if no other project of yours is in the queue, else by number; repair; send `all` again. What is done is skipped |
| `BAD GPU NODE: ruche-gpuNN` | the node offers no working GPU | add it in `~/p14-a-site.sh`: `export P14_BAD_NODES=ruche-gpu13,ruche-gpu16,ruche-gpuNN`; send again |
| `Jobs of track A are waiting or running already` | protection against a double chain | wait, or use `more` |
| `Stopped. These jobs are in the queue ...` | `sbatch` refused in the middle, for example at a queue limit | the listed jobs are valid; send the rest later with `more` |
| pending with `QOSMaxGRESPerUser` | your cards are all in use | wait, or fewer `--cards` |
| rows are left after the last round | not enough time | `submit.sh --submit --cards 4 more`, as often as needed |
| a worker ran out of GPU memory | its row goes back into the list; the pool goes on with one worker less | nothing; if it happens often, run the pilot again |
| `FAILED ... NumericsError` in `status` | a real failure of an arm | leave it. It is reported as a failed row; no setting is changed to make it pass |
| `stuck` in `status` | its process died | nothing; the next pool takes the row after 15 minutes |
| `the checkout has uncommitted changes` | a file was edited on Ruche | `git status`; bring the change through the laptop |
| `was made from other settings of ...`, `rows of another commit` | new code, old lists | `submit.sh --submit setup` |
| `weights_missing`, `weights_differ` | incomplete or other weights | `bash install.sh` again |
| `Disk quota exceeded` | `$WORKDIR` is full | `ruche-quota`; ask before deleting anything |

After a code change, make the package again (section 2), transfer the updated checksum file and every changed file listed in it, then run `bash install.sh --no-environment`, then `submit.sh --submit all`.
Stages whose own code did not change are found again and not computed twice.

A job sent by hand always gets `--output="$P14_STATE/logs/%x-%j.out"`. Without it Slurm writes its log into the checkout, and the next job stops there.

## 9. Bring the results home

The last job writes `state/v4/packed/p14-a-v4-<commit>-<time>.tar.gz` with a digest beside it. On the laptop:

```powershell
cd D:\Project14\p14-parallel\state-a
mkdir from-ruche -Force | Out-Null
scp "${Ruche}:/workdir/$RucheLogin/p14-a/state/v4/packed/p14-a-v4-*.tar.gz*" from-ruche\
dir from-ruche                                                    # note the name of the newest archive

cd D:\Project14\p14-parallel\repo-a-ruche-repair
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
| `v4/report/v31/` | tables of the V3.1 control |
| `runs/<row>/` | per row: `row.json` (what it was), `status.json`, `fit.json` (training, checkpoints, hardware, seconds), `scores/` |
| `studies/`, `pools/`, `v4/pilot/` | known truth and studies; use of the cards; the pilot |
| `manifest.json` | commit, number of finished and failed rows, digest of every file |

Checkpoints and sealed forecasts stay on Ruche, because they are large. If you want them:

```bash
sbatch --output="$P14_STATE/logs/%x-%j.out" jobs/research/a/v4/pack.sbatch --seals          # forecasts, so that scores can be computed again
sbatch --output="$P14_STATE/logs/%x-%j.out" jobs/research/a/v4/pack.sbatch --weights a43    # the weights of one arm
```

## 10. Read the results

Read `v4.md` from top to bottom. The order is on purpose:

1. **What can be asked:** how many queries have a wear reading near each horizon.
2. **Known truth and audits:** if made-up tools without any effect of the past show a gain, H1 is not believed on real tools. If the other world shows no gain, a missing gain on real tools says nothing.
3. **Main arm against its laws and predecessors**, then **from the same present wear**. Improvement is control minus candidate, so positive is better. It counts if the 95% interval lies above 0.
4. **One change at a time:** negative means that taking the part away made the model worse, so the part earns its place.
5. **Other circumstances, overlap, numerics, cost and failures.**

What decides each hypothesis was fixed before any score: [PROTOCOL.md](PROTOCOL.md). Everything on these ten tools is exploratory; they have been scored many times.

The tables can be made again from the scores, without the cluster:

```powershell
$env:PYTHONPATH = "."
$env:P14_STATE = "D:\Project14\p14-parallel\state-a\from-ruche\$name"
$L = "$env:P14_STATE\lists"
& $py -B -m wp12_research.run --config configs/research/a/v4/full.yaml --stage report --manifest "$L\upstream.jsonl,$L\tier1.jsonl,$L\tier2.jsonl,$L\v31\primary.jsonl,$L\v31\extension.jsonl" --out "$env:P14_STATE\again"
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
| hours of the whole list, rows per card, memory | the pilot |
| does MPS start in a job here? | the pilot goes on without it and says so |
| does the lock install as it was resolved? | `install.sh`, step 5 |
| is there a limit on waiting jobs below the 40 elements of the chain? | `sbatch`; the script then lists what was accepted |

Limits used by the scripts, from the [partition guide](https://mesocentre.pages.centralesupelec.fr/user_doc/ruche/07_slurm_partitions_description/): `gpu` V100 32 GB, 24 h, 8 GPUs per user, 10 processors
per GPU; `gpua100` A100 40 GB, 24 h, 4 GPUs per user, 8 processors per GPU; `gpu_test` 1 h; `cpu_short` 1 h; `cpu_med` 4 h.
