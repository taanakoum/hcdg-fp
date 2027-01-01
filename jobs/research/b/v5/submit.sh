#!/bin/bash
# Writes the submission lines of one or more campaigns. Nothing is submitted without --submit, and that needs the owner's approval first.
#   bash jobs/research/b/v5/submit.sh <config> <jobs.jsonl> --profile profile.json [--also <config> <jobs.jsonl>] [--gpus 4] [--rounds 3] [--wave 0] [--hours 24] [--v100] [--exclude node1,node2] [--submit]
# also: a further campaign for the same GPUs. It gets what the first one leaves free, so no GPU waits at the end of a campaign. May be repeated.
# profile: how long, how much memory and how much of a GPU every kind of fit needs, and whether MPS serves better; without it the guesses of hardware.yaml count.
# rounds: jobs one after the other on every GPU. One that finds nothing to do ends after a minute. hours: of one round; short ones start earlier.
# v100: the partition `gpu` instead of `gpua100`, for a campaign whose hardware file says so. One campaign never uses both.
# Nodes that broke before (jobs/research/b/bad_nodes.txt and $P14_STATE/bad_nodes) are always excluded. A farm whose GPU breaks submits itself once more, for another node.
set -euo pipefail
[ $# -ge 2 ] || { sed -n 2,9p "$0"; exit 2; }
CONFIG=$1 LIST=$(realpath "$2"); shift 2
GPUS=4 ROUNDS=3 GO=0 MOST=4 PLACE=() REST=() LISTS=("$CONFIG" "$LIST")
P14_BAD_NODES="${P14_BAD_NODES:-${P14_STATE:-${WORKDIR:-/nowhere}/p14-b/state}/bad_nodes}"
BAD=$( { awk '/^[^#]/ {print $1}' jobs/research/b/bad_nodes.txt; ls "$P14_BAD_NODES" 2>/dev/null || true; } | sort -u | paste -sd, -)
while [ $# -gt 0 ]; do
    case $1 in
        --gpus) GPUS=$2; shift 2 ;; --rounds) ROUNDS=$2; shift 2 ;; --wave) REST+=(--wave "$2"); shift 2 ;; --hours) PLACE+=("--time=$2:00:00"); shift 2 ;;
        --profile) REST+=(--profile "$(realpath "$2")"); shift 2 ;; --also) LISTS+=("$2" "$(realpath "$3")"); REST+=(--also "$2" "$(realpath "$3")"); shift 3 ;;
        --v100) MOST=8 PLACE+=(--partition=gpu --cpus-per-task=10); shift ;; --exclude) BAD="$BAD,$2"; shift 2 ;; --submit) GO=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
for f in "${LISTS[@]}"; do [ -f "$f" ] || { echo "configuration or list not found: $f" >&2; exit 2; }; done
[ "$GPUS" -ge 1 ] && [ "$GPUS" -le "$MOST" ] || { echo "Ruche gives a user at most four A100 or eight V100" >&2; exit 2; }
[ "$GO" = 0 ] || python3 -B jobs/research/b/v5/validate.py || exit 2
if [ "$GO" = 1 ]; then  # the whole answer first: `grep -q` in a pipe ends early, and with pipefail that looked like "nothing found"
    queued=$(squeue -h -u "$(id -un)" -o %j) || { echo "squeue does not answer, so nobody knows whether a farm is queued: nothing was submitted" >&2; exit 2; }
    if grep -q '^p14-b-v5-farm' <<< "$queued"; then echo "a farm is queued already" >&2; exit 2; fi
fi
last="" farms=""
run() {
    if [ "$GO" = 1 ]; then last=$("$@"); last=${last%%;*}; echo "job $last: $*"; else printf '%q ' "$@"; echo; last=JOB; fi  # quoted, so that a line can be copied; JOB: number of the job before
}
# A chain of jobs for every GPU: its next round starts when this one has ended, and does not wait for the GPU that came last out of the queue
for ((g = 0; g < GPUS; g++)); do
    last=""
    for ((i = 0; i < ROUNDS; i++)); do
        run sbatch --parsable ${PLACE[@]+"${PLACE[@]}"} --exclude="$BAD" --array="$g" ${last:+--dependency=afterany:$last} jobs/research/b/v5/farm.sbatch "$CONFIG" "$LIST" ${REST[@]+"${REST[@]}"}
    done
    farms="$farms:$last"
done
for ((i = 0; i < ${#LISTS[@]}; i += 2)); do
    run sbatch --parsable --dependency=afterany"$farms" jobs/research/b/v5/finish.sbatch "${LISTS[i]}" "${LISTS[i + 1]}"
done
[ "$GO" = 1 ] || echo "nothing was submitted (--submit does it)"
