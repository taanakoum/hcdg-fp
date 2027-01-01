#!/bin/bash
# Freezes the list of seals, scores in a new process, then writes the tables, alarms, ablations, transfer and explanations.
#SBATCH --job-name=p14-b-finish
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=ruche-gpu13,ruche-gpu16
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
[ $# -eq 2 ] || { echo "finish.sbatch <config> <jobs.jsonl>" >&2; exit 2; }
CONFIG=$1 LIST=$2
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/b/env.sh || exit 2
set -euo pipefail
checked_or_stop
gpu_or_stop
call() { python -B -m wp13_evidence.run --config "$CONFIG" --manifest "$LIST" --device cuda --require-cuda --threads 4 "$@"; }
call --stage seal --row all
call --stage score --row all
call --stage report
call --stage detect
call --stage ablate
call --stage transfer   # folds finished by the array job are only collected here
call --stage explain --task wear.nonastreda
echo "finished $(date)"
