#!/bin/bash
# One row of a job list per array element: fit, forecast, seal. Never scores. A finished row is skipped, an interrupted one goes on from
# its last stage, and two writers cannot share a row.
#   sbatch --array=0-0 jobs/research/a/rows.sbatch configs/research/a/full.yaml <job list>       one row first
#SBATCH --job-name=p14-a-rows
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --signal=TERM@120
set -euo pipefail
[ "$#" -eq 2 ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "usage: sbatch --array=... rows.sbatch CONFIG JOB_LIST" >&2; exit 2; }
cd "$SLURM_SUBMIT_DIR"
source jobs/research/a/env.sh
echo "job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), commit $(git rev-parse HEAD), list $(sha256sum "$2" | cut -c1-16), $(date)"
need_gpu
srun "$PROJECT14_PYTHON" -B -m wp12_research.run --config "$1" --stage predict --manifest "$2" --row "$SLURM_ARRAY_TASK_ID" --device cuda --require-cuda --threads "$SLURM_CPUS_PER_TASK"
echo "finished $(date)"
