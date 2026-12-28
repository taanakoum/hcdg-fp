#!/bin/bash
# Prints the sbatch commands of one phase. Submits them only with --submit, and that needs the owner's approval of these scripts first.
#   bash jobs/research/a/v4/submit.sh [--submit] [--partition gpu|gpua100] [--cards N] [--rounds N] PHASE
#
#   all      everything from the first check to the archive, one chain. Every step starts by itself when the one before it is done
#   setup    check, then caches, then the job lists, then the pilot on the chosen partition
#   run      physical processes, readers, then all rows of V4 on N cards beside the forecasts of V3.1 on processors, then scores and tables, then the archive
#   more     N more GPU jobs for what is left (the rounds were not enough, or a node failed), then scores, tables, archive
#   studies  the studies of the V3.1 control, on processors, then the archive; when its rows of `run` are finished
#   score    scores, tables and archive of what is finished
#
# A round is N GPU jobs of up to 24 hours beside the V3.1 forecasts on processors. Three rounds are lined up; one that finds nothing left to do ends at once.
# All GPU rows of one comparison run on one kind of card: the partition of the first `run` is remembered, another one is refused.
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
go=0 partition="" cards=4 rounds=3 phase=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --submit) go=1;; --partition) partition=$2; shift;; --cards) cards=$2; shift;; --rounds) rounds=$2; shift;;
        all|setup|run|more|studies|score) phase=$1;; *) sed -n 2,14p "$0" >&2; exit 2;;
    esac
    shift
done
[ -n "$phase" ] || { sed -n 2,14p "$0" >&2; exit 2; }
kept="$P14_STATE/v4/partition"
if [ -f "$kept" ] && [ "$phase" != setup ]; then
    [ -z "$partition" ] || [ "$partition" = "$(cat "$kept")" ] || { echo "the rows run on $(cat "$kept"); one comparison is never mixed from two kinds of cards" >&2; exit 2; }
    partition=$(cat "$kept")
fi
partition=${partition:-gpu}
case "$partition" in gpu) cpus=10 most=8;; gpua100) cpus=8 most=4;; *) echo "unknown GPU partition $partition" >&2; exit 2;; esac
[ "$cards" -le "$most" ] || { echo "$partition gives at most $most GPUs to one user" >&2; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "The checkout has uncommitted changes." >&2; exit 2; }
case "$phase" in all|setup) py -m scripts.research.a.check_jobs >&2;; *) py -m scripts.research.a.check_jobs --lists "$LISTS" >&2;; esac    # the job `lists` checks its lists itself
if [ $go = 1 ] && [[ "$phase" =~ ^(all|setup|run)$ ]] && [ -n "$(squeue -h -u "$USER" -o %j | grep "^p14-a-v4-" || true)" ]; then
    echo "Jobs of track A are waiting or running already: squeue -u $USER. Nothing was submitted; \`more\` adds to them." >&2; exit 2
fi

here=jobs/research/a/v4 logs="$P14_STATE/logs" sent="$P14_STATE/logs/sent-$(date +%Y%m%d-%H%M%S).txt"
[ $go = 0 ] || { mkdir -p "$logs"; : > "$sent"; }
stopped() {  # sbatch may refuse in the middle of a chain, for example at a limit of the queue
    local code=$?
    [ $code = 0 ] || [ $go = 0 ] || [ ! -s "$sent" ] || { echo "Stopped. These jobs are in the queue and stay valid; add the rest later with \`more\`, or take them back with scancel:" >&2; cat "$sent" >&2; }
}
trap stopped EXIT
send() {  # send NAME DEPENDENCY SCRIPT [arguments]: the job ID, or a name for it when nothing is submitted
    local name=$1 after=$2 script=$3 id; shift 3
    local command=(sbatch --parsable ${P14_ACCOUNT:+--account="$P14_ACCOUNT"} --output="$logs/%x-%A_%a.out" --kill-on-invalid-dep=yes ${after:+--dependency="$after"} ${extra[@]+"${extra[@]}"} "$here/$script" "$@")
    if [ $go = 0 ]; then echo "${command[*]}" >&2; echo "<$name>"; return; fi
    id=$("${command[@]}" | cut -d';' -f1); [ -n "$id" ] || return 1
    echo "$id $name" >> "$sent"; echo "$id"
}
gpu_nodes=(--partition="$partition" --cpus-per-task="$cpus" --exclude="${P14_BAD_NODES:-ruche-gpu13,ruche-gpu16}")
new="$V4=$LISTS/upstream.jsonl,$LISTS/tier1.jsonl,$LISTS/tier2.jsonl" first="$V4=$LISTS/upstream.jsonl"
old="$V31=$(printf "$LISTS/v31/%s.jsonl," primary extension secondary tuning interventions challenge)"; old=${old%,}
up="$V31=$LISTS/v31/physics.jsonl,$LISTS/v31/readers.jsonl"
extra=() lists="" pilot="" tables=""

prepare() {  # check, caches, lists, pilot: each only if the one before it succeeded
    local a b
    extra=(); a=$(send check "" check.sbatch)
    extra=("${gpu_nodes[@]}"); b=$(send cache "afterok:$a" cache.sbatch)
    extra=(); lists=$(send lists "afterok:$b" lists.sbatch)
    extra=("${gpu_nodes[@]}"); pilot=$(send pilot "afterok:$lists" pilot.sbatch)
    echo "check $a, cache $b, lists $lists, pilot $pilot"
}
upstream() {  # what everything stands on: physical processes on processors, then the readers. Sets `readers`
    local a
    extra=(--array=0-1); a=$(send physics "${lists:+afterok:$lists}" cpu_pool.sbatch "$first" "$up")
    extra=("${gpu_nodes[@]}" --array="0-$((cards - 1))"); readers=$(send readers "afterany:$a${pilot:+,afterok:$pilot}" gpu_pool.sbatch auto "$first" "$up")
    echo "physical processes $a, readers $readers"
}
work() {  # work ROUNDS DEPENDENCY: rows of V4 on GPUs, forecasts of V3.1 on processors, round after round. Both take up what an earlier step left. Sets `tables`
    local n after=$2 c d
    for ((n = 1; n <= $1; n++)); do
        extra=("${gpu_nodes[@]}" --array="0-$((cards - 1))"); d=$(send "rows-$n" "$after" gpu_pool.sbatch auto "$new" "$old" "$up")
        extra=(--array=0-3); c=$(send "forecasts-v31-$n" "$after" cpu_pool.sbatch "$old" "$up" "$first")
        after="afterany:$c:$d"
        echo "round $n: rows of V4 $d, forecasts of V3.1 $c"
    done
    tables=$after
}
studies() {  # studies DEPENDENCY. What is stored is skipped, so the second job finishes what the first had no time for. Sets `tables`
    local a b
    extra=(); a=$(send studies "$1" studies_v31.sbatch); b=$(send studies-2 "afterany:$a" studies_v31.sbatch)
    echo "studies of V3.1 $a $b"
    tables="afterany:$b"
}
finish() {  # finish DEPENDENCY: scores and tables, then the archive
    local a b
    extra=(); a=$(send score "$1" score.sbatch); b=$(send pack "afterany:$a" pack.sbatch)
    echo "scores and tables $a, archive $b"
}

if [ "$phase" = run ] || [ "$phase" = more ]; then
    echo "from the pilot, rows per card, recompute, MPS: $(py -m wp12_research.v4.pilot --choose "$P14_STATE/v4/pilot/$partition")" >&2
fi
if [ $go = 1 ] && [[ "$phase" =~ ^(all|run)$ ]]; then mkdir -p "$P14_STATE/v4"; echo "$partition" > "$kept"; fi
case "$phase" in
    setup) prepare;;
    all) prepare; upstream; work "$rounds" "afterany:$readers"; studies "$tables"; finish "$tables";;
    run) upstream; work "$rounds" "afterany:$readers"; finish "$tables";;
    more) work 1 ""; finish "$tables";;
    studies) studies ""; extra=(); echo "archive $(send pack "$tables" pack.sbatch)";;
    score) finish "";;
esac
[ $go = 1 ] || echo "Nothing was submitted." >&2
