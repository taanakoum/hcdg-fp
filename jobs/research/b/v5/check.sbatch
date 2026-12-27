#!/bin/bash
# First GPU job: does the GPU compute what the CPU computes, and does a tiny campaign run from the first fit to the report? Nothing else is submitted before it has passed.
#SBATCH --job-name=p14-b-v5-check
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/b/v5/env.sh || exit 2
set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
gpu_or_stop
python -B -m scripts.research.b.gpu_check --out "$P14_STATE/reports/gpu-check-$SLURM_JOB_ID"
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider tests/research/b/v5
python -B -m wp13_evidence.run --config "$V5_CONFIG" --stage fixture --out "$P14_STATE/v5-check-$SLURM_JOB_ID" --device cuda --require-cuda --workers 6 --threads 1
echo "finished $(date)"
