# Track A jobs on Ruche

**Status: prepared for review. Nothing has been submitted.**

For whole lists, of V3.1 too, use [v4](v4/README.md): it runs several rows side by side on one card. The scripts of this folder start one row per GPU and are
kept for single rows and for the GPU evidence of V3.1.

| File | What it does | Resources asked for |
|---|---|---|
| [env.sh](env.sh) | paths, caches and the GPU check; sourced by the others | none |
| [rows.sbatch](rows.sbatch) | one row of a job list: fit, forecast, seal | 1 GPU, 4 cores, 16 GB, 2 h |
| [pilot.sbatch](pilot.sbatch) | the five parts of the GPU evidence on one fitted row | 1 GPU, 4 cores, 24 GB, 2 h |
| [worlds.sbatch](worlds.sbatch) | synthetic worlds with declared truth, one per array element | 2 cores, 8 GB, 4 h, no GPU |
| [score.sbatch](score.sbatch) | joins outcomes with sealed forecasts and writes the tables | 4 cores, 16 GB, 1 h |
| [submit.sh](submit.sh) | prints the commands of a whole list; submits only with `--submit` | none |

**Change of scope.** `CLAUDE.md` allows Ruche only for step 9. The research prompt of 25 December 2026 asks for GPU validation on Ruche for
track A. That widens the plan, not the permission: the owner still reviews every script, and no workload runs on the login node.

**To check before the first submission** (not verified from here): the partition names `gpu`, `cpu_short` and `cpu_med`, the account, and the driver's
CUDA version against the locked torch build.

**Order.** Install the environment ([envs/research/a](../../../envs/research/a/README.md)), upload raw data and weights, run
`--stage preflight --verify`, build the feature stores in a job, run `pilot.sbatch`, then one row with `--array=0-0`, then the list.
