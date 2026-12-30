#!/bin/bash
# How long and how much: every kind of fit makes a few updates on the real recordings, then several copies of one fit run at once, without and with MPS.
#SBATCH --job-name=p14-b-v5-profile
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/b/v5/env.sh || exit 2
set -uo pipefail
echo "job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
checked_or_stop
gpu_or_stop
near
go() { python -B -m wp13_evidence.run --config configs/research/b/v5/profile.yaml --stage profile --out "$V5_OUT" --device cuda --require-cuda --threads 1 --hours 3.5; }
go || exit 1
mps
[ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ] && go   # what is finished is not repeated: only the part with several copies runs again
mps_off
echo "finished $(date)"
