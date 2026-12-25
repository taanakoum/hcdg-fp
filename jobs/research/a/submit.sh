#!/bin/bash
# Prints the sbatch commands of a job list. Submits them only with --submit, and that needs the owner's approval of these scripts first.
#   bash jobs/research/a/submit.sh [--submit] CONFIG JOB_LIST [at most N rows at a time, default 4]
set -euo pipefail
go=0; [ "${1:-}" = "--submit" ] && { go=1; shift; }
[ "$#" -ge 2 ] || { sed -n 2,4p "$0" >&2; exit 2; }
config=$1 list=$2 most=${3:-4} n=$(wc -l < "$2")
[ -z "$(git status --porcelain)" ] || { echo "The checkout has uncommitted changes." >&2; exit 2; }
rows=(sbatch --parsable --array="0-$((n - 1))%$most" jobs/research/a/rows.sbatch "$config" "$list")
if [ $go = 0 ]; then
    echo "mkdir -p logs"
    echo "${rows[@]}"
    echo "sbatch --dependency=afterany:<id of the array> jobs/research/a/score.sbatch $config $list"
    echo "Nothing was submitted. Run one row first: --array=0-0" >&2
else
    mkdir -p logs
    id=$("${rows[@]}")
    sbatch --dependency="afterany:$id" jobs/research/a/score.sbatch "$config" "$list"
fi
