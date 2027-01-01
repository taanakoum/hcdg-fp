#!/bin/bash
# How long and how much: every kind of fit makes a few updates on the real recordings, then several copies of one fit run at once, for every stage that a campaign has many of. First with MPS,
# then one comparison without it. At the end: the better of the two as `profile.json`, and the hours of the main campaign.
#SBATCH --job-name=p14-b-v5-profile
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=ruche-gpu13,ruche-gpu16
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
mps
if [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]; then go || echo "the profile with MPS did not finish"; fi
mps_off
go || exit 1   # what is finished is not repeated
python -B -m scripts.research.b.choose_profile "$V5_OUT" || exit 1
FULL=configs/research/b/v5/full.yaml
python -B -m wp13_evidence.run --config "$FULL" --stage manifest --out "$V5_OUT" > /dev/null && for w in 0 1 2 3; do
    echo "== main campaign, waves 0 to $w"; python -B -m wp13_evidence.run --config "$FULL" --stage cost --manifest "$V5_OUT/jobs.jsonl" --profile "$V5_OUT/profile.json" --wave "$w"
done
echo "finished $(date)"
