#!/bin/bash
# Writes the submission lines of a campaign. Nothing is submitted without --submit, and that needs the owner's approval first.
#   bash jobs/research/b/v5/submit.sh <config> <jobs.jsonl> [--gpus 4] [--rounds 3] [--wave 0] [--profile file.json] [--mps] [--v100] [--exclude node1,node2] [--submit]
# rounds: arrays one after the other. Each goes on where the one before it ran out of time; one that finds nothing to do ends after a minute.
# v100: the partition `gpu` instead of `gpua100`, for a campaign whose hardware file says so. One campaign never uses both.
set -euo pipefail
[ $# -ge 2 ] || { sed -n 2,6p "$0"; exit 2; }
CONFIG=$1 LIST=$(realpath "$2"); shift 2
GPUS=4 ROUNDS=3 WAVE="" PROFILE="" MPS=0 GO=0 MOST=4 PLACE=""
while [ $# -gt 0 ]; do
    case $1 in
        --gpus) GPUS=$2; shift 2 ;; --rounds) ROUNDS=$2; shift 2 ;; --wave) WAVE=$2; shift 2 ;; --profile) PROFILE=$(realpath "$2"); shift 2 ;; --mps) MPS=1; shift ;; --v100) MOST=8 PLACE="$PLACE --partition=gpu --cpus-per-task=10"; shift ;; --exclude) PLACE="$PLACE --exclude=$2"; shift 2 ;; --submit) GO=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[ -f "$CONFIG" ] && [ -f "$LIST" ] || { echo "configuration or list not found" >&2; exit 2; }
[ "$GPUS" -ge 1 ] && [ "$GPUS" -le "$MOST" ] || { echo "Ruche gives a user at most four A100 or eight V100" >&2; exit 2; }
[ "$GO" = 0 ] || python3 -B jobs/research/b/v5/validate.py || exit 2
if [ "$GO" = 1 ]; then  # the whole answer first: `grep -q` in a pipe ends early, and with pipefail that looked like "nothing found"
    queued=$(squeue -h -u "$(id -un)" -o %j) || { echo "squeue does not answer, so nobody knows whether a farm is queued: nothing was submitted" >&2; exit 2; }
    if grep -q '^p14-b-v5-farm' <<< "$queued"; then echo "a farm is queued already" >&2; exit 2; fi
fi
last=""
run() {
    if [ "$GO" = 1 ]; then last=$("$@"); last=${last%%;*}; echo "job $last: ${*: -6}"; else printf '%q ' "$@"; echo; last=JOB; fi  # quoted, so that a line can be copied; JOB: number of the job before
}
for i in $(seq 1 "$ROUNDS"); do
    run sbatch --parsable $PLACE --array=0-$((GPUS - 1)) ${last:+--dependency=afterany:$last} jobs/research/b/v5/farm.sbatch "$CONFIG" "$LIST" "$WAVE" "$PROFILE" "$MPS"
done
run sbatch --parsable --dependency=afterany:"$last" jobs/research/b/v5/finish.sbatch "$CONFIG" "$LIST"
[ "$GO" = 1 ] || echo "nothing was submitted (--submit does it)"
