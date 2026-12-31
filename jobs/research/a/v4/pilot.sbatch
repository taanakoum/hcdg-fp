#!/bin/bash
# How many rows side by side make the most of one GPU? Measured on the main arm and real tools, with and without MPS, then written to
# $P14_STATE/v4/pilot/<partition>/. Submit on both GPU partitions to choose between them.
#SBATCH --job-name=p14-a-v4-pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
begin
need_gpu
stage_in
most=$SLURM_CPUS_PER_TASK out="$P14_STATE/v4/pilot/$SLURM_JOB_PARTITION"
lists="$LISTS/wave1.jsonl"
py -m wp12_research.v4.pilot --config "$V4" --manifest "$lists" --out "$out" --try 1 4 "$((most - 2))" "$most" "4+norecompute" "$most+norecompute" --window 60 --minutes 170
if start_mps; then
    py -m wp12_research.v4.pilot --config "$V4" --manifest "$lists" --out "$out" --try "$((most - 2))" "$most" "$most+norecompute" --window 60 --minutes 45 || echo "THE TRIAL WITH MPS FAILED, see above; the runs go on without it" >&2
fi
echo "rows per card, recompute, MPS: $(py -m wp12_research.v4.pilot --choose "$out")"
py -m wp12_research.run --config "$V4" --stage plan --manifest "$LISTS/wave1.jsonl,$LISTS/wave2.jsonl,$LISTS/wave3.jsonl,$LISTS/wave4.jsonl,$LISTS/wave5.jsonl" --seconds "$out/pilot.json" --cards 4 || echo "no estimate of the hours"
echo "PILOT COMPLETE $(date)"
