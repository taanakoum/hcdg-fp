#!/bin/bash
# Frozen encoder outputs of every recording, activations in front of the last blocks, and the changed recordings of the circumstances. Finished parts are
# left alone.
#SBATCH --job-name=p14-a-v4-cache
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=06:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
begin
need_gpu
py -m wp12_research.run --config "$V4" --stage cache --device cuda --require-cuda --threads "$SLURM_CPUS_PER_TASK"
py -m wp12_research.run --config "$V4" --stage preflight --require-cuda --verify --out "$P14_STATE/v4" > "$P14_STATE/v4/preflight.txt"
du -sh "$P14_STATE"/cache/*
echo "CACHE COMPLETE $(date)"
