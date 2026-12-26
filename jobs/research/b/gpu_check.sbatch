#!/bin/bash
# Is the GPU used and does it compute the same numbers as the CPU? A few minutes; every campaign job waits for it.
#SBATCH --job-name=p14-b-gpucheck
#SBATCH --partition=gpu_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/b/env.sh || exit 2
set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -B -m scripts.research.b.gpu_check --out "$P14_STATE/reports/gpu-check-$SLURM_JOB_ID"
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider tests/research/b -k "scores or gains or double_precision"
echo "finished $(date)"
