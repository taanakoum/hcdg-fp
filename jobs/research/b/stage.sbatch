#!/bin/bash
# One element of an array: every n-th job of one stage of the list. WORKERS processes share the GPU, because one small fit leaves it mostly idle.
#   sbatch --array=0-3 --export=NONE jobs/research/b/stage.sbatch <config> <jobs.jsonl> <stage> <array size>        (submit.sh writes these lines)
# Finished jobs are skipped, so the same command completes an interrupted array. Two elements never hold the same job.
#SBATCH --job-name=p14-b-stage
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%A_%a.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
[ $# -eq 4 ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "see the first lines of this file" >&2; exit 2; }
CONFIG=$1 LIST=$2 STAGE=$3 SIZE=$4 WORKERS=${WORKERS:-4}
cd "$SLURM_SUBMIT_DIR" || exit 2
export B_THREADS=2
source jobs/research/b/env.sh || exit 2
set -uo pipefail
echo "job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), $(date), stage $STAGE, commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -B -c "import torch; torch.zeros(1, device='cuda'); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" || { echo "BAD GPU NODE: $(hostname)" >&2; exit 3; }
pids=()
for w in $(seq 0 $((WORKERS - 1))); do
    python -B -m wp13_evidence.run --config "$CONFIG" --stage "$STAGE" --manifest "$LIST" --row all --shard "$((SLURM_ARRAY_TASK_ID * WORKERS + w))/$((SIZE * WORKERS))" \
        --device cuda --require-cuda --threads 2 > "$P14_STATE/logs/$STAGE-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}-$w.log" 2>&1 &
    pids+=($!)
done
bad=0
for p in "${pids[@]}"; do wait "$p" || bad=1; done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "finished $(date), failed workers: $bad"
exit $bad
