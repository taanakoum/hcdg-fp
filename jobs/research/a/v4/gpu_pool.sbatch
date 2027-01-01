#!/bin/bash
# One GPU, one row per processor side by side on it, for as long as the job lasts. An element of an array per card; any number of them share the lists. What is
# finished is skipped, what was interrupted goes on.
#   gpu_pool.sbatch auto|WORKERS,RECOMPUTE,MPS [--until CONFIG=LIST[,LIST] ...] CONFIG=LIST[,LIST] [CONFIG=LIST ...]
# auto: what the pilot chose for this partition, read when the job starts. --until: the job is for these rows and ends with them; the others fill what they leave empty.
# A card that fails is never worked around: its node is written down, and the job goes back to the queue for another one (bad_node in env.sh).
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
[ "$#" -ge 2 ] || { echo "usage: gpu_pool.sbatch auto|WORKERS,RECOMPUTE,MPS [--until CONFIG=LIST ...] CONFIG=LIST ..." >&2; exit 2; }
choice=$1; shift
begin
need_gpu
[ "$choice" != auto ] || choice=$(py -m wp12_research.v4.pilot --choose "$P14_STATE/v4/pilot/$SLURM_JOB_PARTITION" | tr ' ' ,)
IFS=, read -r workers recompute mps <<< "$choice"; export P14_RECOMPUTE=$recompute
echo "$workers rows side by side, recompute $recompute, MPS $mps"
stage_in
[ "$mps" = 0 ] || start_mps || true
work=(); while [ "$#" -gt 0 ]; do if [ "$1" = --until ]; then work+=(--until "$2"); shift 2; else work+=(--work "$1"); shift; fi; done
pool() { py -m wp12_research.pool "${work[@]}" --kind gpu --workers "$workers" --idle 20 --hours "$(awk -v s="$SECONDS" 'BEGIN {print 23.7 - s / 3600}')"; }
code=0; pool || code=$?
if [ $code = 76 ] && [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]; then    # every process lost the card: was it the card, or what they shared it through?
    stop_mps
    if gpu_sound; then echo "the card works; going on without MPS" >&2; code=0; pool || code=$?; fi
fi
[ $code != 76 ] || { echo "BAD GPU NODE: $(hostname)" >&2; bad_node; }
exit $code
