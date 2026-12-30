#!/bin/bash
# Writes the submission commands of a campaign. Nothing is submitted unless --submit is given, and that needs the owner's approval first.
#   bash jobs/research/b/submit.sh configs/research/b/full.yaml "$P14_STATE/runs/b-full/jobs-....jsonl" [--submit]
# Every stage waits for the one before it (afterok), so a failure stops what depends on it. Run on the login node; it starts no computation there.
set -euo pipefail
CONFIG=$1 LIST=$2 GO=${3:-}
[ -f "$CONFIG" ] && [ -f "$LIST" ] || { echo "configuration or job list not found" >&2; exit 2; }
queued=$(squeue -h -u "${USER:-$(id -un)}" -o %j 2>/dev/null) || [ "$GO" != "--submit" ] || { echo "squeue does not answer: nothing was submitted" >&2; exit 2; }
if grep -q '^p14-b-' <<< "$queued"; then echo "p14-b jobs are queued already; wait for them" >&2; exit 2; fi
count() { grep -c "\"stage\": *\"$1\"" "$LIST" || true; }
last=""
run() {  # name, command
    if [ "$GO" = "--submit" ]; then last=$(eval "$2 ${last:+--dependency=afterok:$last --kill-on-invalid-dep=yes} $3" | cut -d';' -f1); echo "$1: job $last"; else echo "$2 ${last:+--dependency=afterok:<${last}>} $3"; last=$1; fi
}
run gpucheck "sbatch --parsable" jobs/research/b/gpu_check.sbatch
run tokens "sbatch --parsable" jobs/research/b/tokens.sbatch
for s in pretrain train teacher calibrate gain predict; do
    n=$(count $s)
    [ "$n" -gt 0 ] || continue
    size=$(( n < 16 ? 1 : 4 ))   # at most four A100 per user
    run "$s" "sbatch --parsable --job-name=p14-b-$s --array=0-$((size - 1))" "jobs/research/b/stage.sbatch $CONFIG $LIST $s $size"
done
n=$(count train)
size=$(( n < 4 ? 1 : 4 ))
run transfer "sbatch --parsable --job-name=p14-b-transfer --array=0-$((size - 1))" "jobs/research/b/stage.sbatch $CONFIG $LIST transfer $size"
run finish "sbatch --parsable" "jobs/research/b/finish.sbatch $CONFIG $LIST"
