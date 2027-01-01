#!/bin/bash
# One GPU that works on the list until nothing is left or its time ends. All elements of the array, and later arrays, share the list: a fit is claimed by one of them.
#   sbatch --array=0-3 jobs/research/b/v5/farm.sbatch <config> <jobs.jsonl> [--wave 0] [--profile file.json] [--also <config> <jobs.jsonl>]          (submit.sh writes these lines)
# Five minutes before the end the running fits save themselves; the next job goes on from there.
# A GPU that fails under its fits is left: the node is remembered, and this element submits itself once more, for another node. A broken node never works on the list.
#SBATCH --job-name=p14-b-v5-farm
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=ruche-gpu13,ruche-gpu16
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=%x-%A_%a.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
MOVED=0; [ "${1:-}" = --moved ] && { MOVED=$2; shift 2; }
[ $# -ge 2 ] || { echo "see the first lines of this file" >&2; exit 2; }
CONFIG=$1 LIST=$2; shift 2
PROFILE=""; for ((i = 1; i < $#; i++)); do [ "${!i}" = --profile ] && { j=$((i + 1)); PROFILE=${!j}; }; done
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/b/v5/env.sh || exit 2
set -uo pipefail
echo "job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
elsewhere() {  # once, and only with more than an hour left: the work of this element on another node
    [ "$MOVED" = 0 ] && [ "$((SLURM_JOB_END_TIME - $(date +%s)))" -gt 3600 ] || { echo "this element does not move again"; return 0; }
    echo "moved to job $(sbatch --parsable --exclude="$(bad_nodes)" --partition="$SLURM_JOB_PARTITION" --cpus-per-task="$SLURM_CPUS_PER_TASK" --array="${SLURM_ARRAY_TASK_ID:-0}" \
        jobs/research/b/v5/farm.sbatch --moved 1 "$CONFIG" "$LIST" ${REST[@]+"${REST[@]}"})"
}
REST=("$@")   # written as ${REST[@]+...} below: an empty list is an error for a bash before 4.4
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)}"
checked_or_stop
gpu_or_stop elsewhere
near
SHARED=0; [ -n "$PROFILE" ] && SHARED=$(python -B -c "import json, sys; print(int(json.load(open(sys.argv[1]))['mps']))" "$PROFILE")
trap '[ -n "${pid:-}" ] && kill -TERM "$pid" 2>/dev/null' TERM
for life in 1 2; do
    [ "$SHARED" = 1 ] && mps
    python -B -m wp13_evidence.run --config "$CONFIG" --stage farm --manifest "$LIST" --device cuda --require-cuda --threads 1 ${REST[@]+"${REST[@]}"} &
    pid=$!
    wait "$pid"; code=$?
    while kill -0 "$pid" 2>/dev/null; do wait "$pid"; code=$?; done   # the signal ends the first wait, not the farm
    mps_off
    [ "$code" = 9 ] || break
    # the GPU failed under several fits. One crash also ends the neighbours of a shared GPU, so a node that passes a longer test gets a second chance, and no third
    echo "the GPU failed under its fits, $(date)"
    sound=0; gpu_sound 120 0.9 || sound=$?
    [ "$sound" = 0 ] && [ "$life" = 1 ] && continue
    [ "$sound" = 0 ] && bad_node "failed twice under several fits, although it passed the tests"
    elsewhere
    break
done
echo "finished $(date), exit $code"
exit "$code"
