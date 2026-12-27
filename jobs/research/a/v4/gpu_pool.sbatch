#!/bin/bash
# One GPU, several rows side by side, for as long as the job lasts. An element of an array per card; any number of them share the lists. What is
# finished is skipped, what was interrupted goes on.
#   gpu_pool.sbatch WORKERS RECOMPUTE MPS CONFIG=LIST[,LIST] [CONFIG=LIST ...]       RECOMPUTE and MPS: 0 or 1, all three from the pilot
#SBATCH --job-name=p14-a-v4-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=4G
#SBATCH --time=24:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
[ "$#" -ge 4 ] || { echo "usage: gpu_pool.sbatch WORKERS RECOMPUTE MPS CONFIG=LIST ..." >&2; exit 2; }
workers=$1 mps=$3; export P14_RECOMPUTE=$2; shift 3
begin
need_gpu
stage_in
[ "$mps" = 0 ] || start_mps || true
work=(); for w in "$@"; do work+=(--work "$w"); done
py -m wp12_research.pool "${work[@]}" --kind gpu --workers "$workers" --hours 23.7 --idle 20
