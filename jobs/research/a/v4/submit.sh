#!/bin/bash
# Prints the sbatch commands of one phase. Submits them only with --submit, and that needs the owner's approval of these scripts first.
#   bash jobs/research/a/v4/submit.sh [--submit] [--partition gpu|gpua100] [--cards N] PHASE
#
#   setup    check, then caches, then the job lists, then the pilot on the chosen partition
#   run      physical processes, readers, then all rows of V4 on N cards beside the forecasts of V3.1 on processors, then scores and tables, then the archive
#   more     N more GPU jobs for what is left (24 hours were not enough, or a node failed), then scores, tables, archive
#   studies  the studies of the V3.1 control, on processors, then the archive; when its rows of `run` are finished
#   score    scores, tables and archive of what is finished
#
# All GPU rows of one comparison run on one kind of card: the partition of the first `run` is remembered, another one is refused.
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
go=0 partition="" cards=4 phase=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --submit) go=1;; --partition) partition=$2; shift;; --cards) cards=$2; shift;;
        setup|run|more|studies|score) phase=$1;; *) sed -n 2,12p "$0" >&2; exit 2;;
    esac
    shift
done
[ -n "$phase" ] || { sed -n 2,12p "$0" >&2; exit 2; }
kept="$P14_STATE/v4/partition"
if [ -f "$kept" ] && [ "$phase" != setup ]; then
    [ -z "$partition" ] || [ "$partition" = "$(cat "$kept")" ] || { echo "the rows run on $(cat "$kept"); one comparison is never mixed from two kinds of cards" >&2; exit 2; }
    partition=$(cat "$kept")
fi
partition=${partition:-gpu}
case "$partition" in gpu) cpus=10 most=8;; gpua100) cpus=8 most=4;; *) echo "unknown GPU partition $partition" >&2; exit 2;; esac
[ "$cards" -le "$most" ] || { echo "$partition gives at most $most GPUs to one user" >&2; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "The checkout has uncommitted changes." >&2; exit 2; }
py -m scripts.research.a.check_jobs $([ "$phase" = setup ] || echo --lists "$LISTS") >&2

here=jobs/research/a/v4 logs="$P14_STATE/logs" n=0
[ $go = 0 ] || mkdir -p "$logs"
send() {  # send NAME DEPENDENCY SCRIPT [arguments]: the job ID, or a name for it when nothing is submitted
    local name=$1 after=$2 script=$3; shift 3
    local command=(sbatch --parsable ${P14_ACCOUNT:+--account="$P14_ACCOUNT"} --output="$logs/%x-%A_%a.out" --kill-on-invalid-dep=yes ${after:+--dependency="$after"} ${extra[@]+"${extra[@]}"} "$here/$script" "$@")
    if [ $go = 1 ]; then "${command[@]}" | cut -d';' -f1; else echo "${command[*]}" >&2; echo "<$name>"; fi
}
gpu_nodes=(--partition="$partition" --cpus-per-task="$cpus" --exclude="${P14_BAD_NODES:-ruche-gpu13,ruche-gpu16}")
extra=()

if [ "$phase" = setup ]; then
    a=$(send check "" check.sbatch)
    extra=("${gpu_nodes[@]}"); b=$(send cache "afterok:$a" cache.sbatch)
    extra=(); c=$(send lists "afterok:$b" lists.sbatch)
    extra=("${gpu_nodes[@]}"); d=$(send pilot "afterok:$c" pilot.sbatch)
    echo "check $a, cache $b, lists $c, pilot $d"
elif [ "$phase" = studies ]; then
    a=$(send studies "" studies_v31.sbatch); b=$(send pack "afterany:$a" pack.sbatch)
    echo "studies $a, archive $b"
else
    after=""
    if [ "$phase" != score ]; then
        read -r workers recompute mps < <(py -m wp12_research.v4.pilot --choose "$P14_STATE/v4/pilot/$partition")
        echo "from the pilot: $workers rows per card, recompute $recompute, MPS $mps" >&2
        [ $go = 0 ] || echo "$partition" > "$kept"
        all="$V4=$LISTS/upstream.jsonl,$LISTS/tier1.jsonl,$LISTS/tier2.jsonl"
        old="$V31=$(ls "$LISTS"/v31/{primary,extension,secondary,tuning,interventions,challenge}.jsonl | paste -sd,)"
        up="$V31=$LISTS/v31/physics.jsonl,$LISTS/v31/readers.jsonl"
        if [ "$phase" = run ]; then
            extra=(); a=$(send physics "" cpu_pool.sbatch "$V4=$LISTS/upstream.jsonl" "$up")
            extra=("${gpu_nodes[@]}" --array="0-$((cards - 1))")
            b=$(send readers "afterany:$a" gpu_pool.sbatch "$workers" "$recompute" "$mps" "$V4=$LISTS/upstream.jsonl" "$up")
            extra=(--array=0-3); c=$(send forecasts-v31 "afterany:$b" cpu_pool.sbatch "$old" "$up")
            extra=("${gpu_nodes[@]}" --array="0-$((cards - 1))"); d=$(send rows "afterany:$b" gpu_pool.sbatch "$workers" "$recompute" "$mps" "$all" "$old" "$up")
            after="afterany:$c:$d"
        else
            extra=("${gpu_nodes[@]}" --array="0-$((cards - 1))"); d=$(send rows "" gpu_pool.sbatch "$workers" "$recompute" "$mps" "$all" "$old" "$up")
            extra=(--array=0-3); c=$(send forecasts-v31 "" cpu_pool.sbatch "$old" "$up")
            after="afterany:$c:$d"
        fi
    fi
    extra=(); e=$(send score "$after" score.sbatch)
    f=$(send pack "afterany:$e" pack.sbatch)
    echo "scores $e, archive $f"
fi
[ $go = 1 ] || echo "Nothing was submitted." >&2
