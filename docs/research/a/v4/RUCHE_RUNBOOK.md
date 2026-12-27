# Running track A on Ruche: V4 with V3.1 as its control

Everything from an empty folder on the cluster to the tables on the laptop. The laptop only runs short tests; every fit runs here.

**State on 27 December 2026: prepared, never submitted.** The scripts were checked with `bash -n`, a header check and a small synthetic run on
the laptop. No run time below is a guess: what is not known yet is measured by the pilot.

| Needs the owner's yes | Why |
|---|---|
| any `sbatch`, also through `submit.sh --submit` | project rule: scripts are reviewed before a submission |
| `gpu` or `gpua100`, and how many cards | cost and queue; the pilot gives the numbers |

## In short

```bash
bash jobs/research/a/v4/submit.sh setup                    # prints the commands; add --submit to send them
bash jobs/research/a/v4/submit.sh --cards 4 run            # after the pilot
bash jobs/research/a/v4/submit.sh --cards 4 more           # as often as rows are left
bash jobs/research/a/v4/submit.sh studies                  # studies of the V3.1 control
```

Then copy one archive home, check it, and write the report from it (section 7).

## 1. Connect and place things

On the laptop, in PowerShell. Every new window needs the two variables again.

```powershell
$RucheLogin = "your-ruche-login"
$Ruche = "$RucheLogin@ruche.mesocentre.universite-paris-saclay.fr"
ssh $Ruche
```

| On Ruche | Holds |
|---|---|
| `$WORKDIR/p14-a/repo` | the code, on branch `step-20-a-neural-generative` |
| `$WORKDIR/p14-a/env` | the Python environment of track A. Never the `p14` environment, which belongs to WP09 |
| `$WORKDIR/p14-a/state` | everything that is written: features, checkpoints, forecasts, scores, logs |
| `$WORKDIR/p14_data/raw/nonastreda` | raw recordings; there already if WP09 ran on this account |
| `$WORKDIR/hf_cache` | pretrained weights; there already if WP09 ran on this account |

`$WORKDIR` is `/workdir/<login>`: 500 GB, no backup. `$HOME` has 50 GB and only gets one small settings file. Check with `ruche-quota`.

The login node is for copying, installing and submitting. Nothing is computed there.

## 2. Install once

### Code

The branch is not on GitHub, so it travels as one file. On the laptop:

```powershell
cd D:\Project14\p14-parallel\repo-a
git status --short                                   # must print nothing
git bundle create D:\Project14\p14-parallel\handoff-a\p14-a.bundle step-20-a-neural-generative
ssh $Ruche "mkdir -p /workdir/$RucheLogin/p14-a"
scp D:\Project14\p14-parallel\handoff-a\p14-a.bundle "${Ruche}:/workdir/$RucheLogin/p14-a/"
```

On Ruche:

```bash
cd "$WORKDIR/p14-a"
git clone -b step-20-a-neural-generative p14-a.bundle repo
cd repo
git -c url."git@github.com:".insteadOf="https://github.com/" submodule update --init     # HMM-model at the pinned commit, read only
git submodule status                                 # af87d7f4a4918c4976f34bdefe3d2b385c775f8f, without a + or - in front
```

If GitHub cannot be reached with a key from there, take the submodule from a clone that exists on Ruche, for example the one of the wear labels:

```bash
git config submodule.external/HMM-model.url "$WORKDIR/p14-wear"
git -c protocol.file.allow=always submodule update --init
```

A later version: make the bundle again, copy it, then `git fetch ../p14-a.bundle step-20-a-neural-generative && git merge --ff-only FETCH_HEAD`.
New code gives new job lists (section 4). Stages whose own code did not change are found again and not computed twice.

### Environment

```bash
module load anaconda3/2023.09-0/none-none            # other names: module avail anaconda
conda create -y -p "$WORKDIR/p14-a/env" python=3.11
cd "$WORKDIR/p14-a/repo"
PYTHONNOUSERSITE=1 "$WORKDIR/p14-a/env/bin/python" -m pip install --no-cache-dir --only-binary :all: -r envs/research/a/requirements-linux.lock
```

Never `conda init` or `conda activate`: they change `~/.bashrc`. The jobs call the Python of the environment by its full path.
The lock holds the versions of the laptop, resolved for Rocky 8: torch 2.7.1 with CUDA 11.8, which has kernels for the V100 and the A100. If a
package cannot be installed, stop and note it instead of loosening the lock by hand.

### Settings, data, weights

```bash
cp jobs/research/a/v4/site.example.sh "$HOME/p14-a-site.sh"      # then adapt it; every job reads it
source "$HOME/p14-a-site.sh" && mkdir -p "$P14_STATE/logs"
ls "$WORKDIR/p14_data/raw/nonastreda"                            # forces_xyz_raw.mat, tool, chip, work
```

If the raw data are not there (1.3 GB), on the laptop:

```powershell
cd D:\Project14\data\raw
tar -czf D:\Project14\p14-parallel\handoff-a\nonastreda.tar.gz nonastreda
Get-FileHash D:\Project14\p14-parallel\handoff-a\nonastreda.tar.gz
scp D:\Project14\p14-parallel\handoff-a\nonastreda.tar.gz "${Ruche}:/workdir/$RucheLogin/p14-a/"
```

and on Ruche `sha256sum` (it must be the same number), then
`mkdir -p "$WORKDIR/p14_data/raw" && tar -xzf "$WORKDIR/p14-a/nonastreda.tar.gz" -C "$WORKDIR/p14_data/raw"`.

Weights, on the login node, because compute nodes are expected to have no internet. Files that are there already are not loaded again:

```bash
cd "$WORKDIR/p14-a/repo" && source "$HOME/p14-a-site.sh"
PYTHONPATH="$PWD" "$PROJECT14_PYTHON" -B - <<'PY'
from huggingface_hub import snapshot_download
from wp12_research import encoders
for e in encoders.registry().values():
    print(snapshot_download(e["repo"], revision=e["revision"], allow_patterns=list(e["files"])))
PY
```

Every weight file is compared with its registered SHA-256 when it is opened.

## 3. First phase: `setup`

```bash
cd "$WORKDIR/p14-a/repo"
bash jobs/research/a/v4/submit.sh setup                          # read what it would send
bash jobs/research/a/v4/submit.sh --submit setup                 # after the owner's yes
```

| Job | Where | Does | Look at |
|---|---|---|---|
| check | `gpu_test`, 1 GPU, 1 h | GPU, weights, raw files; CPU against CUDA in double precision (1e-7 absolute, 1e-5 relative); the complete way on made-up tools | `v4/preflight.json`; the log ends with `CHECK PASSED` |
| cache | 1 GPU, 6 h at most | frozen encoder outputs, activations in front of the last blocks, corrupted recordings | `CACHE COMPLETE`; `problems` in `v4/preflight.json` is empty |
| lists | `cpu_short` | all job lists of V4 and V3.1 for this commit, and a check of them | `LISTS COMPLETE`; `v4/now/about.json` |
| pilot | 1 GPU, 4 h at most | how many rows side by side make the most of a card, with and without MPS | `v4/pilot/<partition>/pilot.json` |

Paths are below `$P14_STATE`, logs in `$P14_STATE/logs`. Each job starts only if the one before it succeeded.

To choose between the two kinds of card, send the pilot to the other one as well:

```bash
sbatch --partition=gpua100 --cpus-per-task=8 --exclude=ruche-gpu13,ruche-gpu16 --output="$P14_STATE/logs/%x-%j.out" jobs/research/a/v4/pilot.sbatch
```

and compare the time that the whole list would need. `plan` plays the list through with the measured seconds; it computes nothing else:

```bash
source jobs/research/a/v4/env.sh
for p in gpu gpua100; do
    py -m wp12_research.run --config "$V4" --stage plan --manifest "$LISTS/upstream.jsonl,$LISTS/tier1.jsonl" --seconds "$P14_STATE/v4/pilot/$p/pilot.json" --cards 4
done
```

This loop is short and reads files only. If the login node is busy, run it in `srun --partition=cpu_short --time=00:10:00 --pty bash`.
One comparison is never mixed from two kinds of cards: `submit.sh` remembers the partition of the first `run` and refuses another one.

## 4. What the lists hold

Counted on 27 December 2026; `v4/now/about.json` has the numbers of the present commit.

| List | Rows | Contents |
|---|---:|---|
| `upstream` | 282 | physical processes (141, processors) and readers (141, GPU) that V4 stands on, also without the tools that choose the epochs |
| `tier1` | 3,680 | every arm, circumstance and study with seed 17; the main arms and their matched control with seeds 17, 43 and 101 |
| `tier2` | 4,660 | the other arms with seeds 43 and 101 |
| `v31/physics`, `v31/readers` | 376, 536 | the same two first steps for the candidates of V3.1 |
| `v31/primary`, `extension`, `secondary`, `tuning`, `interventions`, `challenge` | 60, 210, 680, 50, 50, 6 | the V3.1 control, its memory extension (V3.2) and its ablations |

Four stages of an arm, its forecasts under each group of circumstances, its audit: each is a row. Arms that agree up to a stage share that row.
Rows are named after everything that determines them, so a list of old code can never be mixed with a new one. Lists are never changed; the link
`v4/now` points to those of the present commit. The first tier is useful alone: it answers every question of the specification with at least one seed.

## 5. The runs

```bash
bash jobs/research/a/v4/submit.sh --cards 4 run                  # read, then with --submit
```

| Step | Job | Waits for |
|---|---|---|
| physical processes | `cpu_pool.sbatch`, 40 processors | |
| readers | `gpu_pool.sbatch`, N cards | physical processes |
| V3.1 forecasts | 4 × `cpu_pool.sbatch` | readers |
| all of V4 | `gpu_pool.sbatch`, N cards, up to 24 h each | readers |
| scores and tables | `score.sbatch`, no GPU, no model | both |
| archive | `pack.sbatch` | scores |

If rows are left after 24 hours, send `more`. It is safe at any time and as often as needed: finished rows are skipped, interrupted ones go on.
`studies` can be sent when the V3.1 forecasts are finished.

### How the cards stay busy

| Measure | Why |
|---|---|
| Several rows side by side on one card, in processes that stay alive | the networks are small and start thousands of short kernels; one process leaves most of the card idle |
| Their number comes from the pilot | the smallest number within 5% of the best throughput that leaves a tenth of the card's memory free |
| MPS only if the pilot finds it at least 5% faster | processes that share a card through MPS also share its faults |
| Recomputing activations or keeping them: the faster one that fits | both give the same numbers |
| The ready row with the longest chain behind it goes first | no card waits for one last chain at the end |
| Features are copied to the local disk of the node first | many small reads never reach the shared file system |
| Physical processes, V3.1 forecasts, scores and tables run on processors | they would hold a GPU without using it |
| A pool without a ready row for 20 minutes ends | the card is given back |
| Ten minutes before the end the training state is stored, and every ten minutes in between | a time limit or a dead node costs minutes, not a day |

What is **not** done to save time: fewer particles, draws, seeds, folds or arms. If the budget is short, the second tier waits.

## 6. Watch and repair

```bash
squeue -u "$USER"
cd "$WORKDIR/p14-a/repo" && source jobs/research/a/v4/env.sh
py -m wp12_research.run --config "$V4" --stage status --manifest "$LISTS/upstream.jsonl,$LISTS/tier1.jsonl,$LISTS/tier2.jsonl"
tail -n 20 "$P14_STATE"/logs/p14-a-v4-gpu-*.out
tail -n 3 "$P14_STATE"/pools/*/gpu.csv                            # use and memory of each card, every 30 s
```

`status` counts the rows per stage, names every failed one with its reason and how many rows wait for it.

| You see | Meaning | Do |
|---|---|---|
| `BAD GPU NODE: ruche-gpuNN`, exit code 3 | the node offers no working GPU | add it to `P14_BAD_NODES` in the site file, separated by commas with `ruche-gpu13,ruche-gpu16`; send again |
| `CUDA is not available` | same, or a CPU partition | there is no fallback to the processor on purpose |
| pending with `QOSMaxGRESPerUser` | your other jobs hold the GPUs that one user may have | wait, or fewer `--cards` |
| `DependencyNeverSatisfied`, or a job is gone | the job before it failed | read its log, repair, send the phase again |
| a worker says it is out of GPU memory | its row goes back into the list; the pool goes on with one worker less | nothing; if it happens often, run the pilot again |
| `the checkout has uncommitted changes` | a file was edited on the cluster | `git status`, and bring the change through the laptop |
| `rows of another commit` | the code is newer than the lists | send `lists.sbatch` again |
| `weights_missing`, `weights_differ` | the cache of the weights is incomplete or another version | section 2, weights |
| `the feature store differs from the one of the job list` | features were built again | send `lists.sbatch` again |
| `FAILED ... NumericsError` | a real failure of an arm | leave it. It is reported as a failed row; do not change a setting to make it pass |
| `stuck` in `status` | its process died | nothing; the next pool takes the row after 15 minutes |
| `$'\r': command not found` | Windows line ends | copy the code as a bundle, not by hand |
| quota exceeded | `$WORKDIR` is full | `ruche-quota`; ask before deleting anything |

A job sent by hand always gets `--output="$P14_STATE/logs/%x-%j.out"`. Without it Slurm writes its log into the checkout, and the next job stops because the
checkout has a new file.

## 7. Bring the results home

`pack.sbatch` writes one archive without checkpoints: lists, status, reports and scores of every row, failed ones too, audits, studies, pilot, use of
the cards, tables, and the SHA-256 of every file. On the laptop:

```powershell
cd D:\Project14\p14-parallel\state-a
mkdir from-ruche
scp "${Ruche}:/workdir/$RucheLogin/p14-a/state/v4/packed/p14-a-v4-*.tar.gz*" from-ruche\
cd D:\Project14\p14-parallel\repo-a
$py = "D:\Project14\hcdg-fp\.venv\Scripts\python.exe"
& $py -B -m scripts.research.a.pack_results --verify ..\state-a\from-ruche\<name>.tar.gz --unpack ..\state-a\from-ruche\<name>
```

It must print `every file is as it was packed`. An archive that was damaged on the way is refused, and nothing outside the new folder is written.

The tables are inside as `v4/report/v4.md` and `v4.json`, with CSV files for a paper in `v4/report/tables`, and those of V3.1 in `v4/report/v31`. They can be
made again from the scores, without the cluster:

```powershell
$env:P14_STATE = "D:\Project14\p14-parallel\state-a\from-ruche\<name>"
$L = "$env:P14_STATE\lists"
& $py -B -m wp12_research.run --config configs/research/a/v4/full.yaml --stage report --manifest "$L\upstream.jsonl,$L\tier1.jsonl,$L\tier2.jsonl,$L\v31\primary.jsonl,$L\v31\extension.jsonl" --out "$env:P14_STATE\again"
```

| Also possible | Command on Ruche |
|---|---|
| the sealed forecasts, so that the scores can be computed again | `sbatch --output="$P14_STATE/logs/%x-%j.out" jobs/research/a/v4/pack.sbatch --seals` |
| the weights of one arm | `sbatch --output="$P14_STATE/logs/%x-%j.out" jobs/research/a/v4/pack.sbatch --weights a43` |

Numbers enter the project's logs only from these files, with the commit that stands in `manifest.json`.

## 8. Not known until the first jobs

| Open | Answered by |
|---|---|
| hours of the whole list, rows per card, memory | the pilot and `--stage plan` |
| does MPS start in a job here? | the pilot goes on without it and says so |
| does the lock install as it was resolved? | section 2 |
| must a project be named (`--account`)? | the first `sbatch`; then `P14_ACCOUNT` in the site file |
| have compute nodes internet? | not needed: every job works offline |

Limits used by the scripts, from the [partition guide](https://mesocentre.pages.centralesupelec.fr/user_doc/ruche/07_slurm_partitions_description/): `gpu` V100 32 GB, 24 h, at
most 8 GPUs per user; `gpua100` A100 40 GB, 24 h, at most 4; `gpu_test` 1 h; `cpu_short` 1 h; `cpu_med` 4 h.
`python -B -m scripts.research.a.check_jobs` compares every script with them.
