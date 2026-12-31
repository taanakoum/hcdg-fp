#!/bin/bash
# Everything that is needed to check and to write up the results, without checkpoints, in one archive with a digest for every file.
#   pack.sbatch [--seals] [--weights ARM]
#SBATCH --job-name=p14-a-v4-pack
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
begin
slurm_states
py -m scripts.research.a.pack_results --state "$P14_STATE" --lists "$LISTS" --out "$P14_STATE/v4/packed" "$@"
