#!/bin/bash
# Joins the sealed forecasts with the outcomes, one process per core, none of which loads a model; then the tables, no GPU: report/wave1 speaks of wave 1 alone,
# report/wave2 of waves 1 and 2, report of the last wave asked for and all before it. Each says what is missing in it.
#   score.sbatch [WAVES]        4, the campaign, or 5 with its optional extension. The tables of V3.1 by itself are written each time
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
waves=${1:-4} n=$SLURM_CPUS_PER_TASK bad=0 ids=() every="" lists="" v31=""
for ((w = 1; w <= waves; w++)); do every+=",$LISTS/wave$w.jsonl,$LISTS/v31/wave$w.jsonl"; done
for ((i = 0; i < n; i++)); do
    py -m wp12_research.run --config "$V4" --stage score --manifest "${every#,}" --part "$i/$n" & ids+=($!)
done
for i in "${ids[@]}"; do wait "$i" || { bad=1; echo "a part of the scoring failed, see above" >&2; }; done
for ((w = 1; w <= waves; w++)); do    # a report that fails does not keep the others back, and the job still ends as failed
    lists+=",$LISTS/wave$w.jsonl" v31+=",$LISTS/v31/wave$w.jsonl" out="$P14_STATE/v4/report/wave$w"
    [ "$w" != "$waves" ] || out="$P14_STATE/v4/report"
    py -m wp12_research.run --config "$V4" --stage report --manifest "${lists#,}$v31" --out "$out" || { bad=1; echo "NO REPORT in $out" >&2; }
done
# V3.1 on its own question: full against level_only, the exchange that may refute A-H1, its single changes, and the decisions with its forecasts
old=${v31#,}; [ "$waves" != 5 ] || old=$(printf "$LISTS/v31/%s.jsonl," primary extension secondary tuning interventions challenge)
{ py -m wp12_research.run --config "$V31" --stage report --manifest "${old%,}" --out "$P14_STATE/v4/report/v31"; } || { bad=1; echo "NO REPORT of V3.1" >&2; }
exit $bad
