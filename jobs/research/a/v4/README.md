# V4 jobs on Ruche

**Prepared for review. Nothing has been submitted.** How to use them, from the empty account to the tables: [RUCHE_RUNBOOK.md](../../../../docs/research/a/v4/RUCHE_RUNBOOK.md).

| File | Does | Asks for |
|---|---|---|
| [submit.sh](submit.sh) | prints the commands of one phase; sends them only with `--submit` | nothing |
| [site.example.sh](site.example.sh) | paths of one account, to be copied to `$HOME/p14-a-site.sh` | |
| [env.sh](env.sh) | environment of every job: paths, GPU check, bad nodes, features on the local disk, MPS | |
| [bad_nodes.txt](bad_nodes.txt) | GPU nodes that failed in earlier projects, each with its evidence; no job runs there | |
| [check.sbatch](check.sbatch) | is this node, environment and code sound? | 1 GPU of `gpu_test`, 1 h |
| [cache.sbatch](cache.sbatch) | frozen encoder outputs and corrupted recordings | 1 GPU, 6 h |
| [lists.sbatch](lists.sbatch) | job lists of the present commit | 2 cores, 30 min |
| [pilot.sbatch](pilot.sbatch) | how many rows per card, with what in memory, with or without MPS? | 2 GPUs, 4 h |
| [cpu_pool.sbatch](cpu_pool.sbatch) | physical processes, forecasts of V3.1 | 40 cores, 4 h |
| [gpu_pool.sbatch](gpu_pool.sbatch) | everything of V4 and the readers, one row per processor side by side | 1 GPU per element, 24 h; 8 elements by default |
| [studies_v31.sbatch](studies_v31.sbatch) | known-truth worlds and studies of the V3.1 control | 40 cores, 4 h |
| [score.sbatch](score.sbatch) | joins forecasts and outcomes, writes the tables; loads no model | 40 cores, 4 h |
| [pack.sbatch](pack.sbatch) | results as one archive with digests | 4 cores, 1 h |

`python -B -m scripts.research.a.check_jobs [--lists FOLDER]` checks the scripts and the lists and sends nothing.
