#!/bin/bash
# Rows without a neural network on a GPU: physical processes of V3.1 and its forecasts. One process per core.
#   cpu_pool.sbatch [--only physics] CONFIG=LIST[,LIST] [CONFIG=LIST ...]        --only: rows of this stage, and no waiting for others
#SBATCH --job-name=p14-a-v4-cpu
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
only=(); [ "${1:-}" != --only ] || { only=(--only "$2"); shift 2; }
[ "$#" -ge 1 ] || { echo "usage: cpu_pool.sbatch [--only STAGE] CONFIG=LIST[,LIST] ..." >&2; exit 2; }
begin
stage_in
work=(); for w in "$@"; do work+=(--work "$w"); done
py -m wp12_research.pool "${work[@]}" ${only[@]+"${only[@]}"} --kind cpu --workers "$SLURM_CPUS_PER_TASK" --hours 3.8 --idle 20 --stagger 0.2
