# Running B V5 on Ruche

For the person who starts the jobs. It goes from an empty account to the tables on the laptop, in the order in which things have to happen. Every command is run from the root of the clone.

**State of this package.** Nothing has been submitted. The code was tested on a laptop CPU, part by part; no V5 network has been trained on a GPU, and none at its real size on real recordings. Therefore the first job rehearses everything (section 4) and measures it (section 5), and no run time is given here: section 6 turns the measurements into hours, and only then is the campaign started. Every submission needs the owner's approval (`submit.sh` prints its commands and submits nothing without `--submit`).

## 1. What will run

| Campaign | File in `configs/research/b/v5/` | Question | Fits and forecasts |
|---|---|---|---|
| Rehearsal | `rehearsal.yaml`, `rehearsal-transfer.yaml` | does every arm and every stage run on the real recordings and a real GPU? Tiny networks, one update per fit; its numbers mean nothing | 538 rows: 294 fits, 160 sets of forecasts, 78 audits; transfer 43 rows: 33 fits, 27 sets of forecasts |
| Profile | `profile.yaml` | seconds and memory of every kind of fit, how many fit on one GPU at once, depth of `v5-dense-flops` | 124 rows: 92 fits, 27 sets of forecasts |
| **Main** | `full.yaml` | all registered arms and ablations on 10 folds: the primary questions with three seeds, the comparisons with one | 8,055 rows: 4,490 fits, 3,340 sets of forecasts |
| Transfer | `transfer.yaml` | a whole data set is new; 0, 1, 2, 4 or 8 labelled assets of it | 6,419 rows: 6,315 fits, 6,085 sets of forecasts |
| Held-out setting | `setting.yaml` | cutting or running conditions that were never seen | 1,699 rows: 1,305 fits, 345 sets of forecasts |
| Held-out device | `device.yaml` | a camera position that was never seen (MATWI only) | 456 rows: 348 fits, 92 sets of forecasts |
| Optional, last: recovery | `synthetic-{task,redundant,xor,null}.yaml` | synthetic worlds in which the value of every source is known. They say nothing about a machine | 146 rows: 114 fits, 24 sets of forecasts each |

A row of a list is one fit, one set of forecasts, or one small CPU step; in the transfer campaign a row adapts a network and forecasts with it, so it counts as both. Arms share every step that is identical for them, so the main list is much shorter than arms × stages × folds × seeds.

**Waves of the main campaign.** Each wave is sealed and scored as a whole. The registered comparison is wave 0; no arm and no setting may change after its outcomes were opened.

| Wave | Seeds | What | Rows |
|---|---|---|---|
| 0 | 17, 43, 101 | tier 1, the primary questions: `v5`, `v5-free`, `v5-plain`, `v5-dense`, `v5-large`, `v4`, `plain`, `v3`, `field`, on undisturbed recordings | 1,771 rows: 1,260 fits, 380 sets of forecasts |
| 1 | 17 | the same networks under the 22 disturbances (no new fit), and tier 2: the comparisons that the specification asks for | 3,989 rows: 1,470 fits, 2,460 sets of forecasts |
| 2 | 43, 101 | the eight controls of V5-H3 to V5-H7 again, so that every registered hypothesis has three seeds | 790 rows: 620 fits, 160 sets of forecasts |
| 3 | 17 | tier 3, finer ablations, and tier 4, controls of pretraining, encoders and text | 1,444 rows: 1,080 fits, 340 sets of forecasts |
| 4 | – | teachers without one data set, for the effect of the population on a gain | 61 rows: 60 fits |

Wave 0 answers the primary hypothesis (V5-H1) and V5-H2 with three seeds. V5-H3 to V5-H7 need arms of wave 1 and are answered after wave 2, with three seeds. What the other parts contribute rests on seed 17; a comparison uses the seeds that both arms have. **Two more seeds** for these are optional: add the line `- {seeds: [43, 101], tiers: [2, 3]}` to `waves` in `arms.yaml` and write a new list; finished fits are found again. If the time does not suffice for everything, stop after a wave, never inside one.

Two comparisons of the specification need a word. `v5-dense-flops` is as deep as it must be to need as many operations as V5; the profile counts that depth (section 5), and no farm starts wave 1 without it. An independent note as text source has no arm, because no data set has one.

## 2. Limits of the cluster that the jobs respect

| Partition | Used for | Limit |
|---|---|---|
| `gpua100` | all fits and forecasts | 24 h, four A100 per user, eight cores per GPU |
| `cpu_med` | sealing, scoring, tables | 4 h |
| `gpu` (V100) | only as a fallback, section 11 | 24 h, eight per user, no bf16 |

**Broken nodes.** Two GPU nodes failed under earlier runs of Project 14, and no job of this track goes there: `ruche-gpu13` (the driver lost the GPU at the start of a job) and `ruche-gpu16` (all 16 fits of two jobs crashed 20 minutes after a passed test). The list with the reasons is `jobs/research/b/bad_nodes.txt`. Every GPU job names them in `--exclude`; the environment variable `SBATCH_EXCLUDE` had no effect on Ruche. A node that breaks under one of our own jobs is added by that job, as a file in `$P14_STATE/bad_nodes/`, and `submit.sh` excludes it from then on. To use a node again after its repair, delete its file there, or take it out of `bad_nodes.txt` and of the job files (`validate.py` compares them) and commit.

The login node copies, installs and submits; it computes nothing. Compute nodes have no internet. The environment is `p14-b`; the existing `p14` is never touched. All jobs are called `p14-b-v5-…`, and no job stops another one.

## 3. Setup, once

**Code.** The branch and the submodule travel as two files (39 MB), so the cluster needs no access to GitHub, and the commit that runs is exactly the one on the laptop. On the laptop, in PowerShell, from the root of the clone; replace `<…>`:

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

## 4. The first job: tokens, check, profile

```bash
python3 -B jobs/research/b/v5/validate.py             # reads the job files, starts nothing
sbatch jobs/research/b/v5/start.sbatch                # one A100, at most 24 hours; needs the owner's approval
```

It does three things on one GPU, so that one place in the queue is enough, and stops at the first that fails:

1. `tokens.sbatch`: native tokens of all recordings, once for all campaigns. The pretrained encoders run on the GPU, 64 recordings at a time; before anything is written, one recording per encoder is compared with the CPU.
2. `v5/check.sbatch`: the check that everything else waits for, below.
3. `v5/profile.sbatch`: the measurements of section 5, and the hours of the main campaign.

Submitted again after an interruption, every part goes on where it stopped, and a check that has passed for this commit is skipped. Each part can also be submitted alone, in this order.

Every GPU job begins with a test of the card that lasts 20 seconds: 70 % of the memory is written and read back, and the same product and gradient are computed again and again and compared bit by bit. `BAD GPU NODE` in the log means that this test failed. Then submit the first job again with `sbatch --exclude=ruche-gpu13,ruche-gpu16,<node> …`; an option on the command line replaces the one in the file, so it has to name all three. The farms of section 7 do this by themselves.

The check has these steps:

| Step | What has to be seen |
|---|---|
| `gpu` | the GPU computes in double precision what the CPU computes, and bf16 works. If not, nothing else runs |
| `gpu_v5` | the same for eleven V5 networks, one per kind of arithmetic: forecasts, gains, weights, losses and gradients agree within 1e-7 absolute and 1e-5 relative, and independent draws within their Monte Carlo error |
| `tests` | every test file of track B, on the CPU of the node |
| `plan` | every binding line of the plan has an answer in `conformance.csv`, and every test named there has run and passed; a skipped test is no answer |
| `preflight` | encoders, recordings and tokens are there |
| `rehearsal` | every arm and every stage, from the first pretraining to the audits, the seal, the scores and the tables: real recordings, real encoders through the cache, tiny networks, one update per fit, one of four folds |
| `transfer` | the same for a data set that no network has seen (CWRU after NASA), with all ways and up to two labelled assets |

It ends with a table of exit codes and with `PASSED` or `NOT PASSED`. Only a passed check leaves the mark `$P14_STATE/checks/<commit>`, and **no later job starts without the mark of its commit**. After any change of the code the check has to pass again; only `hardware.yaml` and `arms.yaml` in `configs/research/b/v5/` may change, because section 5 fills them in. What runs is always what was committed: a job stops if a tracked file differs.

If the rehearsal fails, its log names every row that failed with its reason; nothing hides behind the first one. Logs are in `$P14_STATE/reports/check-<job>/`, those of single fits in `$P14_STATE/rehearsal/<commit>/b-v5-rehearsal/farm/logs/`. `no answer in the data` is no failure. Submitted again for the same commit, the check goes on where it stopped and tries what had failed once more. Look at the memory of the node as well: `sacct -j <job> --format=JobID,Elapsed,MaxRSS,ReqMem`. The jobs ask for 32 GB for all processes of a farm, and nobody has measured that yet.

## 5. What was measured, and the two files it fills in

The third part of the first job (alone: `sbatch jobs/research/b/v5/profile.sbatch`) runs the real networks on the real recordings for a few updates, one kind of fit after the other. Then it runs several copies of one fit at the same time, more and more of them until the throughput falls or the memory ends. It does this for each stage that a campaign has many of (pretraining, utility, routing, domain, joint training, forecasts), for a small teacher and for the large network. All of it happens with the NVIDIA Multi-Process Service (MPS), and the joint fit once more without. What is finished is not repeated if the job is submitted again.

The better of the two ways becomes `$OUT/profile.json`. Its summary stands at the end of the log:

| Entry | Meaning |
|---|---|
| `mps`, `updates_per_second` | which way was better, and by how much. The farm follows the profile; there is no option for it |
| `fits_at_once` | for each stage, the number of fits beyond which the GPU does no more work per second |
| `flop_layers` | depth at which `v5-dense-flops` needs as many operations as V5 |

Write the measured values into the configuration and **commit them**, because the jobs run only what was committed:

```bash
C=configs/research/b/v5/full.yaml OUT=$P14_STATE/v5 P=$P14_STATE/v5/profile.json
python -B -m scripts.research.b.choose_profile $OUT --write        # workers and reserve_gb in hardware.yaml, flop_layers in arms.yaml
git diff && git -c user.name=ruche -c user.email=ruche@localhost commit -am "Measured values"
```

These settings are outside the digest of the campaign, so they change no result, and the mark of the check stays valid for these two files.

## 6. List and cost

The log of the first job already shows the hours of waves 0 to 3, but without `v5-dense-flops`, whose depth was not known then. With the committed values:

```bash
python -B -m wp13_evidence.run --config $C --stage preflight --out $OUT        # ends with an empty list of problems
python -B -m wp13_evidence.run --config $C --stage manifest --out $OUT
python3 -B jobs/research/b/v5/validate.py --list $OUT/jobs.jsonl
for w in 0 1 2 3; do python -B -m wp13_evidence.run --config $C --stage cost --manifest $OUT/jobs.jsonl --profile $P --wave $w; done
```

`cost` gives hours alone on a GPU per stage and wave, and hours on the wall for the GPUs and workers of `hardware.yaml`. The lower number assumes that every fit stops as soon as its patience allows, the upper one that every fit uses all its epochs. A kind of fit that was never measured is listed as `NOT COUNTED`. `--wave w` includes the waves before it. `GPUs filled to` is the share of the GPUs' time in which as many fits run as serve the card best. The rest is waiting for long chains of fits, and section 9 says how to fill it.

**This is the moment to ask for approval**, with the printed hours. If wave 0 alone exceeds the budget, `v5-large` can be left out first. The folds and seeds of the registered comparison stay.

## 7. Start

```bash
bash jobs/research/b/v5/submit.sh $C $OUT/jobs.jsonl --gpus 4 --rounds 2 --wave 0 --profile $P            # prints
bash jobs/research/b/v5/submit.sh $C $OUT/jobs.jsonl --gpus 4 --rounds 2 --wave 0 --profile $P --submit   # submits
```

Every GPU gets a chain of `--rounds` jobs, one after the other. A round that finds nothing to do ends after a minute. Number of rounds: the hours of `cost` divided by 24, rounded up, plus one. `--hours 12` asks for shorter rounds, which the queue starts earlier; double the number of rounds then. The last job seals, scores and writes the tables on `cpu_med`.

After wave 0 has been reported, the same command with `--wave 1`, then `--wave 2` and `--wave 3`. For wave 4 (teachers without one data set), leave `--wave` out.

### Why the GPUs stay busy

| Measure | Effect |
|---|---|
| One farm per GPU instead of one job per fit | no queueing between fits; a fit starts seconds after another ends |
| A GPU is filled by measured loads | the profile says for every kind of fit how much of a card and how much memory it takes. The farm starts fits until the card, its memory or its eight cores are used up: many forecasts side by side, or few large networks, or both mixed |
| Memory is promised, not guessed | a fit starts only if its measured need still fits; one that runs out is repeated once or twice with twice the promise, its neighbours go on |
| Several campaigns can share the GPUs | what the first list leaves free goes to the next one (`--also`, section 9), so no GPU waits at the end of a wave for the last long fit |
| Longest remaining chain first, wave before wave | no GPU waits at the end for one long chain |
| Four farms share one list | claims are files; a farm that dies loses its claims after ten minutes |
| Every GPU has its own chain of jobs | the next round of a GPU does not wait for the GPU that came last out of the queue |
| A GPU that breaks is left | two or more fits that lose the device within half an hour, or a failed test of the card, end the farm on this node. It is tested for two minutes; after a second failure, or a failed test, the node is remembered and the farm submits itself once more for another node. What failed there counts against no fit |
| Recordings are opened once per GPU | all fits of a farm share the opened recordings, their fingerprints and their tokens; on the laptop this and the next line cut the processor time of a Nonastreda batch from 387 to 133 ms, with the same numbers in every batch |
| Tokens stay in half precision until they are on the GPU | half of the copying, and the GPU widens them |
| Data and tokens on the disk of the node | no small random reads over the network |
| Pretrained encoders run once | fits read their tokens; only the arms `v5-native-…`, which train the end of these encoders, `v5-multiscale`, `v5-patches` and `v5-words`, which read with another one, and the explanations read the recordings again |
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
| `failed`, kind `killed` | a process was ended from outside three times, for example at the time limit of the job | forget the failure as below and submit again. Training goes on from its last saved epoch. What the ended attempt had finished lies in `left/` inside the folder of the fit; nothing has to be moved or deleted by hand |
| `BAD GPU NODE` in a log | the node is broken. It was remembered, and a farm has moved by itself: the log names the new job (`moved to job …`) | nothing, if it moved. Otherwise submit again: `submit.sh` leaves the node out. The last job of the chain does not wait for a farm that has moved: if its log says `WAITING`, submit `v5/finish.sbatch` again afterwards. Tell the administrators of the cluster |
| `failed`, kind `device` | this fit lost the GPU three times, on nodes that passed their test | look at the log of the fit; `submit.sh … --exclude <node>` if it was always the same node |
| `failed`, kind `code` | an error in the program; it is not tried again | read `$OUT/b-v5/farm/logs/<run>.log`, correct it, write a new list (finished fits keep their place only if the code digest is the same) |
| `blocked` | stands on something that failed | repairs itself after the cause is gone. A seal, its scores and `between` are run at the end all the same, and name what is missing |
| `unsupported` | the data have no answer, for example no complete life for `life-matching` | nothing: the seal and the report name it with its reason |
| the job ends at once with `NOT CHECKED` or `tracked files differ` | no passed check of this commit, or a change that was not committed | section 4; commit or undo |
| the seal says `nothing is sealed: audit … found … leaks` | an arm learns from something that it must not see | stop. The forecasts of that arm are worth nothing; correct the code, check again. Other findings of an audit are named in the seal and the report and stop nothing |
| GPU use below 60 % with all workers running | the cores are busy, or the profile does not fit this campaign | compare `top` on the node with the eight cores of the job. With free cores, measure again (`v5/profile.sbatch`) before the next round; the farm learns the memory of finished fits by itself |

To forget old failures after their cause was removed (files only, so the login node may do it), and then submit again as in section 7:

```bash
python -B -m wp13_evidence.run --config $C --stage status --manifest $OUT/jobs.jsonl --retry
```

**Never change the code during a wave.** The digest of the code is part of every run, a list refuses other code, and a new list would start from the beginning. Keep a second clone for work on the code. A later version arrives with `transfer.ps1 code` again, then `git pull --rebase` in the clone, which keeps the commit of section 5.

One fit alone, for example to look at it: `--stage train --row <number or run ID> --stop-after 1`. The same command without `--stop-after` goes on.

## 9. The other campaigns

The same three steps, each with its own configuration. They share data, tokens and the measured profile; `cost` counts what it knows and names the rest.

```bash
MORE=()
for n in transfer setting device; do
  python -B -m wp13_evidence.run --config configs/research/b/v5/$n.yaml --stage manifest --out $P14_STATE/v5-$n
  MORE+=(--also configs/research/b/v5/$n.yaml $P14_STATE/v5-$n/jobs.jsonl)
done
bash jobs/research/b/v5/submit.sh $C $OUT/jobs.jsonl "${MORE[@]}" --gpus 4 --rounds 4 --wave 0 --profile $P
```

This only prints. With `--also`, every GPU works on all named campaigns: a fit of the first is always preferred, and the others get what it leaves free. This is the best use of the GPUs near the end of a wave. Each campaign is still sealed, scored and reported by itself, by a job of its own. `--wave` counts for all of them. Wave 0 of these campaigns has seed 17, `--wave 1` the seeds 43 and 101. Only one set of farms can be queued at a time (`submit.sh` refuses a second one), because four GPUs are the limit of a user.

Suggested order: main wave 0 with transfer behind it, main waves 1 and 2 with setting and device behind them, main waves 3 and 4.

**Optional, and last: recovery.** The four files `synthetic-*.yaml` go through the same steps (`for n in synthetic-task synthetic-redundant synthetic-xor synthetic-null`). They ask whether the method finds a value that is known, and help to read a result of the main campaign that surprises. They need no recordings and answer nothing about a machine.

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
| `hypotheses.csv`, `comparisons.csv` | V5-H1 to H7; every arm against the one it was registered against, with interval, sign-flip test, Holm, and the influence of single assets. `seeds` is the number of seeds behind a comparison: only those that both arms have |
| `overview.csv`, `per_asset.csv` | losses and readable errors; T10 is marked as exploratory. Means over every seed that an arm has: for a difference of two arms read `comparisons.csv` |
| `robustness.csv`, `ages.csv` | outages of one and more sources, blocks of lost releases, delays, noise, blur, wrong clocks, silent sensors; worth of an old release |
| `gains.csv`, `exceedance.csv`, `pairs.csv`, `sources.csv`, `regimes.csv`, `conflicts.csv` | how well a gain is foretold, by task, horizon and source; interactions; one observation for two tasks |
| `routing.csv`, `access.csv`, `experts.csv` | regret against ordinary attention and against hindsight; selection of sources at equal access; use of the experts |
| `transfer.csv`, `probes.csv`, `unknown.csv` | loss by budget and way, regret against learning from the support alone; frozen states; a fault class that nobody showed |
| `explanations.csv`, `agreement.csv` | what a forecast stood on: the change after one region of a recording was deleted, against random deletions of the same size; do two seeds name the same source and the same regions. The single records are in `b-v5/explain/<run>/records.jsonl` and `regions.jsonl` |
| `recovery.csv` | synthetic worlds: true, realized and predicted gains side by side |
| `teachers.csv`, `audits.csv`, `fits.csv`, `failures.csv` | disagreement of the teachers; gradients of every part; time, memory and epochs; what failed, had no answer, did not end or never began |

A report can be written again at any time, on the laptop as well: `--stage report --manifest <folder>/jobs.jsonl`. It reads scores, records and statuses, never a recording or a label.

## 11. If the A100 are not available

`hardware-v100.yaml` is for the partition `gpu`. A V100 has no bf16, so the campaign gets another digest and is a campaign of its own: copy `full.yaml`, change `name` and `include.hardware`, profile again, and submit with `--v100 --gpus 8`. Arms are never compared across two kinds of GPU.

## 12. Disk

The work folder has 500 GB. Checkpoints are the largest part; `du -sh $OUT/b-v5/*` shows them by stage. They are needed until the last wave is sealed, because later arms start from earlier steps. Nothing in this package deletes anything: what can go after the results have been fetched and compared is the owner's decision.
