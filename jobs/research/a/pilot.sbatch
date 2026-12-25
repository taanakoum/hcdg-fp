#!/bin/bash
# GPU evidence (F2): encoders, precision, filter, whole objective, latency. Needs one fitted row and the trunk store. Scores nothing.
#   sbatch jobs/research/a/pilot.sbatch configs/research/a/full.yaml <job list> <row>
#SBATCH --job-name=p14-a-pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
[ "$#" -eq 3 ] || { echo "usage: sbatch pilot.sbatch CONFIG JOB_LIST ROW" >&2; exit 2; }
cd "$SLURM_SUBMIT_DIR"
source jobs/research/a/env.sh
echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse HEAD), $(date)"
need_gpu
run() { srun "$PROJECT14_PYTHON" -B "$@"; }
run -m wp12_research.run --config "$1" --stage cache --device cuda --require-cuda
run -m wp12_research.run --config "$1" --stage predict --manifest "$2" --row "$3" --device cuda --require-cuda
failed=0
for part in encoders precision filter joint latency; do  # every part runs even when an earlier one fails; the job then ends with an error
    run scripts/research/a/gpu_pilot.py --part $part --config "$1" --manifest "$2" --row "$3" || { echo "FAILED: $part"; failed=1; }
done
echo "finished $(date)"
exit $failed
