#!/bin/bash
# Native tokens of Mantis, DINOv2 and Qwen for all recordings, on one GPU. An interrupted job goes on with the first missing file.
#SBATCH --job-name=p14-b-tokens
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=ruche-gpu13,ruche-gpu16
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/b/env.sh || exit 2
set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
gpu_or_stop
python -B -m wp13_evidence.run --config configs/research/b/tokens.yaml --stage cache --device cuda --require-cuda --threads 4
echo "finished $(date)"
