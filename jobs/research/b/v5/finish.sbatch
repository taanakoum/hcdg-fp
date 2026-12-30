#!/bin/bash
# After the forecasts of a wave: the list of all seals, then the outcomes, then the tables. No GPU. What is not ready yet is said and left.
#SBATCH --job-name=p14-b-v5-finish
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
[ $# -eq 2 ] || { echo "finish.sbatch <config> <jobs.jsonl>" >&2; exit 2; }
CONFIG=$1 LIST=$2
cd "$SLURM_SUBMIT_DIR" || exit 2
export B_THREADS=4
source jobs/research/b/v5/env.sh || exit 2
set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
checked_or_stop
run() { python -B -m wp13_evidence.run --config "$CONFIG" --stage "$1" --manifest "$LIST" "${@:2}"; }
run status
run seal
run score --threads 1 --workers "$SLURM_CPUS_PER_TASK"
run between --threads 4
run report
echo "finished $(date)"
