#!/bin/bash
# First job: is this node, this environment and this code sound? GPU check, assets, CPU against CUDA in double precision, the fixture.
#SBATCH --job-name=p14-a-v4-check
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
begin
need_gpu
py -m wp12_research.run --config "$V4" --stage preflight --require-cuda --out "$P14_STATE/v4" > "$P14_STATE/v4/preflight.txt" || echo "preflight names what is missing (stores come with the next job): $P14_STATE/v4/preflight.json"
py -m pytest -p no:cacheprovider --import-mode=importlib -q tests/research/a/v4/test_a_v4_devices.py tests/research/a/v4/test_a_v4_reference.py -rs
py -m wp12_research.run --config "$V4" --stage fixture --out "$P14_STATE/v4/$SLURM_JOB_ID"
echo "CHECK PASSED $(date)"
