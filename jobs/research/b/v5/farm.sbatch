#!/bin/bash
# One GPU that works on the list until nothing is left or its time ends. All elements of the array, and later arrays, share the list: a fit is claimed by one of them.
#   sbatch --array=0-3 jobs/research/b/v5/farm.sbatch <config> <jobs.jsonl> [wave] [profile.json]          (submit.sh writes these lines)
# Five minutes before the end the running fits save themselves; the next job goes on from there.
#SBATCH --job-name=p14-b-v5-farm
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=%x-%A_%a.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
[ $# -ge 2 ] || { echo "see the first lines of this file" >&2; exit 2; }
CONFIG=$1 LIST=$2 WAVE=${3:-} PROFILE=${4:-} USE_MPS=${5:-0}
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/b/v5/env.sh || exit 2
set -uo pipefail
echo "job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
checked_or_stop
gpu_or_stop
near
[ "$USE_MPS" = 1 ] && mps
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)}"
python -B -m wp13_evidence.run --config "$CONFIG" --stage farm --manifest "$LIST" --device cuda --require-cuda --threads 1 ${WAVE:+--wave "$WAVE"} ${PROFILE:+--profile "$PROFILE"} &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null' TERM
wait "$pid"; code=$?
while kill -0 "$pid" 2>/dev/null; do wait "$pid"; code=$?; done   # the signal ends the first wait, not the farm
mps_off
echo "finished $(date), exit $code"
exit "$code"
