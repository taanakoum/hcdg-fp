#!/bin/bash
# Where a campaign stands. Reads files only, so it may run on a login node.   bash jobs/research/b/v5/status.sh <config> <jobs.jsonl>
cd "$(dirname "$0")/../../../.." || exit 1
source jobs/research/b/v5/env.sh || exit 2
echo "== jobs of track B"; squeue -u "$(id -un)" -o "%.14i %.20j %.2t %.10M %.10l %R" | grep -E "JOBID|p14-b" || true
echo "== fits"; python -B -m wp13_evidence.run --config "$1" --stage status --manifest "$2"
echo "== GPU, last hour of every farm (mean use in percent, memory in MB, processes)"
find "$(dirname "$2")" -name 'usage-*.csv' -mmin -120 | while read -r f; do
    tail -n 60 "$f" | awk -F, -v n="$(basename "$f" .csv)" '$2 ~ /^[0-9]/ {u += $2; m += $3; p += $5; k++} END {if (k) printf "%-40s %5.0f %8.0f %5.1f\n", n, u / k, m / k, p / k}'
done
echo "== logs with errors"; grep -lE "Traceback|BAD GPU NODE|oom-kill|DUE TO TIME LIMIT" p14-b-v5-*.out 2>/dev/null | tail -n 10 || true
