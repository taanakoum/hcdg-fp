#!/bin/bash
# How to make the most of one GPU? Measured on the main arm and real tools, then written to $P14_STATE/v4/pilot/<partition>/. Two cards at once: element 0 lets
# the processes take turns, element 1 lets them run their kernels at the same time (MPS). One process per processor in both; what is tried is how much of the
# activations stays in memory. An entry that does not fit is tried again with fewer processes. Submit on both GPU partitions to choose between them.
#SBATCH --job-name=p14-a-v4-pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
begin
need_gpu
stage_in
n=$SLURM_CPUS_PER_TASK out="$P14_STATE/v4/pilot/$SLURM_JOB_PARTITION"
measure() { py -m wp12_research.v4.pilot --config "$V4" --manifest "$LISTS/wave1.jsonl" --out "$out" --try "$n+lives" "$n+norecompute" "$n" --window 60 --minutes 150; }
if [ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ]; then measure
elif ! start_mps || ! measure; then echo "THE TRIAL WITH MPS FAILED, see above; the runs go on without it" >&2; fi
chosen=$(py -m wp12_research.v4.pilot --choose "$out" || true)
echo "rows per card, recompute, MPS: ${chosen:-the other element has still to finish}"
best="$out/pilot.json"; [ "${chosen##* }" != 1 ] || best="$out/pilot-mps.json"
[ ! -f "$best" ] || py -m wp12_research.run --config "$V4" --stage plan --manifest "$LISTS/wave1.jsonl,$LISTS/wave2.jsonl,$LISTS/wave3.jsonl,$LISTS/wave4.jsonl,$LISTS/wave5.jsonl" --seconds "$best" --cards 8 || echo "no estimate of the hours"
echo "PILOT COMPLETE $(date)"
