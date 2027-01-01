# GPU jobs of track B

Nothing here has been submitted. The owner reviews the files first; `submit.sh` only prints its commands unless `--submit` is added.

The jobs of the second generation (B V5) are in `v5/`, with a runbook of their own: `docs/research/b/v5/RUNBOOK-RUCHE.md`. They use `env.sh` and `tokens.sbatch` from here; the other files here belong to V3.

**Change of scope.** The repository allowed Ruche for step 9 only. Track B needs it for the GPU check and for the registered campaigns. That needs the owner's approval, which is not given yet.

| File | What it does | Asks for |
|---|---|---|
| `env.sh` | Modules, the environment `p14-b` (never `p14`), folders below `$WORKDIR/p14-b`, the test of a GPU, the memory of broken nodes | - |
| `bad_nodes.txt` | Nodes whose GPU broke under earlier runs, with the reason. Every GPU job excludes them, and `v5/validate.py` checks that | - |
| `gpu_check.sbatch` | Small check before anything long: forward and backward pass of every head, all eight views, double precision against the CPU, mixed precision, memory, speed | 1 GPU, short |
| `tokens.sbatch` | Native tokens of Mantis, DINOv2 and Qwen, once for all campaigns, computed on the GPU | 1 GPU, 4 h limit |
| `stage.sbatch` | One element of an array; four processes share one GPU | 1 GPU, 8 h limit |
| `finish.sbatch` | List of seals, scoring in a new process, tables, alarms, ablations, explanations | 1 GPU, 8 h limit |
| `v5/check.sbatch` | The check of a commit: GPU against CPU, all tests, a rehearsal of the whole V5 campaign on the real recordings. `stage.sbatch` and `finish.sbatch` start only if it has passed for their commit | 1 GPU, 12 h limit |
| `v5/start.sbatch` | Tokens, check and profile in one job | 1 GPU, 24 h limit |
| `submit.sh` | Prints the whole chain, each stage waiting for the one before it | - |

**Before the first job**, on the login node (it only copies and installs; it starts no computation):

1. Clone the branch with its submodule, and create the environment `p14-b` from `envs/research/b/requirements-ruche.txt`.
2. Copy the prepared recordings `state-b/data` to `$P14_STATE/data`, and the label files named in `env.sh` to `$P14_STATE/labels`.
3. Download the three pretrained encoders at the revisions in `configs/research/b/encoder_registry.yaml` into `$HF_HOME`. Compute nodes are offline.
4. `bash -c 'source jobs/research/b/env.sh && python -B -m wp13_evidence.run --config configs/research/b/full.yaml --stage preflight'` checks the files and writes the job list.
5. `bash jobs/research/b/submit.sh configs/research/b/full.yaml <job list>` prints what would be submitted.

**Order.** `gpu_check` first, on its own. Only if it passes: tokens, `v5/check.sbatch`, then `full.yaml`, then `transfer.yaml`, `device.yaml` and `setting.yaml`. The time limits are guesses until the check has measured the speed.

**If something stops.** Submit the same command again. Finished jobs are skipped, a fit goes on from its last epoch, and the token cache goes on with the first missing file. A list of jobs belongs to one version of the
code and one configuration; after any change, `preflight` writes a new one.
