#!/bin/bash
# Joins the sealed forecasts with the outcomes, one process per core, none of which loads a model; then the tables. No GPU.
#SBATCH --job-name=p14-a-v4-score
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
begin
n=$SLURM_CPUS_PER_TASK bad=0 ids=()
old=$(ls "$LISTS"/v31/{primary,extension,secondary,tuning,interventions,challenge}.jsonl 2>/dev/null | paste -sd,)
for ((i = 0; i < n; i++)); do
    py -m wp12_research.run --config "$V4" --stage score --manifest "$LISTS/tier1.jsonl,$LISTS/tier2.jsonl${old:+,$old}" --part "$i/$n" & ids+=($!)
done
for i in "${ids[@]}"; do wait "$i" || bad=1; done
py -m wp12_research.run --config "$V4" --stage report --manifest "$LISTS/upstream.jsonl,$LISTS/tier1.jsonl,$LISTS/tier2.jsonl${old:+,$LISTS/v31/primary.jsonl,$LISTS/v31/extension.jsonl}" --out "$P14_STATE/v4/report"
[ -z "$old" ] || py -m wp12_research.run --config "$V31" --stage report --manifest "$old" --out "$P14_STATE/v4/report/v31"
exit $bad
