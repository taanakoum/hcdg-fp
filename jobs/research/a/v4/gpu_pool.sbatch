#!/bin/bash
# One GPU, several rows side by side, for as long as the job lasts. An element of an array per card; any number of them share the lists. What is
# finished is skipped, what was interrupted goes on.
#   gpu_pool.sbatch auto|WORKERS,RECOMPUTE,MPS CONFIG=LIST[,LIST] [CONFIG=LIST ...]       auto: what the pilot chose for this partition, read when the job starts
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
[ "$#" -ge 2 ] || { echo "usage: gpu_pool.sbatch auto|WORKERS,RECOMPUTE,MPS CONFIG=LIST ..." >&2; exit 2; }
choice=$1; shift
begin
[ "$choice" != auto ] || choice=$(py -m wp12_research.v4.pilot --choose "$P14_STATE/v4/pilot/$SLURM_JOB_PARTITION" | tr ' ' ,)
IFS=, read -r workers recompute mps <<< "$choice"; export P14_RECOMPUTE=$recompute
echo "$workers rows side by side, recompute $recompute, MPS $mps"
need_gpu
stage_in
[ "$mps" = 0 ] || start_mps || true
work=(); for w in "$@"; do work+=(--work "$w"); done
py -m wp12_research.pool "${work[@]}" --kind gpu --workers "$workers" --hours 23.7 --idle 20
