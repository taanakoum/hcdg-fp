#!/bin/bash
# Joins sealed forecasts with the outcomes and writes the tables. A separate process that never loads a model; no GPU.
#   sbatch jobs/research/a/score.sbatch configs/research/a/full.yaml <job list>
#SBATCH --job-name=p14-a-score
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
[ "$#" -eq 2 ] || { echo "usage: sbatch score.sbatch CONFIG JOB_LIST" >&2; exit 2; }
cd "$SLURM_SUBMIT_DIR"
source jobs/research/a/env.sh
"$PROJECT14_PYTHON" -B -m wp12_research.run --config "$1" --stage score --manifest "$2"
"$PROJECT14_PYTHON" -B -m wp12_research.run --config "$1" --stage report --manifest "$2" --out "$P14_STATE/reports"
