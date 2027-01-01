#!/bin/bash
# Prints the sbatch commands of one phase. Submits them only with --submit, and that needs the owner's approval of these scripts first.
#   bash jobs/research/a/v4/submit.sh [--submit] [--partition gpu|gpua100] [--cards N] [--rounds N] PHASE       cards: all that one user gets, 8 or 4
#
#   start      check, caches, lists, pilot, then wave 1 with its tables: the main question once per tool. Begin with this one
#   continue   waves 2 to 4 in N rounds, tables after every round, then the archive. Any time after `start`. This ends the campaign
#   all        both in one chain. Every step starts by itself when the one before it is done
#
#   setup      only check, caches, lists and pilot
#   wave1      only wave 1, its tables and the archive; after `setup`
#   more       one more round for what is left of waves 1 to 4 (the rounds were not enough, or a node failed), then tables and archive
#   score      tables and archive of what is finished
#   extend     optional, many times the work of all the others: wave 5 (first the other two seeds of every arm, then all other pairs), the studies of the V3.1 control, tables, archive
#
# A round is N GPU jobs of up to 24 hours, then the V3.1 forecasts on processors. Three rounds are lined up; one that finds nothing left to do ends at once.
# Wave 1 has too few rows to fill its cards. Its jobs take rows of waves 2 to 4 into the empty places, and end as soon as wave 1 is done, so its tables do not wait.
# No job runs on a node of bad_nodes.txt, here or in $P14_STATE. Waves are fixed in the lists (wp12_research/v4/jobs.py), before any score: a pool takes the earliest row that is ready, and what is finished is never done twice.
# All GPU rows of one comparison run on one kind of card: the partition of the first wave is remembered, another one is refused.
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
go=0 partition="" cards="" rounds=3 phase=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --submit) go=1;; --partition) partition=$2; shift;; --cards) cards=$2; shift;; --rounds) rounds=$2; shift;;
        start|continue|all|setup|wave1|more|score|extend) phase=$1;; *) sed -n 2,20p "$0" >&2; exit 2;;
    esac
    shift
done
[ -n "$phase" ] || { sed -n 2,20p "$0" >&2; exit 2; }
kept="$P14_STATE/v4/partition"
if [ -f "$kept" ] && [ "$phase" != setup ]; then
    [ -z "$partition" ] || [ "$partition" = "$(cat "$kept")" ] || { echo "the rows run on $(cat "$kept"); one comparison is never mixed from two kinds of cards" >&2; exit 2; }
    partition=$(cat "$kept")
fi
partition=${partition:-gpu}
case "$partition" in gpu) cpus=10 most=8;; gpua100) cpus=8 most=4;; *) echo "unknown GPU partition $partition" >&2; exit 2;; esac
cards=${cards:-$most}
[ "$cards" -le "$most" ] || { echo "$partition gives at most $most GPUs to one user" >&2; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "The checkout has uncommitted changes." >&2; exit 2; }
queued() { squeue -h -u "$USER" -n "$1" -o %F 2>/dev/null | sort -u | paste -sd: || true; }    # queued NAME: the jobs of that name that wait or run
lists=""; [[ ! "$phase" =~ ^(continue|extend)$ ]] || lists=$(queued p14-a-v4-lists)    # sent right after `start`: the lists are still to be written
if [ -n "$lists" ] || [[ "$phase" =~ ^(all|setup|start)$ ]]; then py -m scripts.research.a.check_jobs >&2    # the job `lists` checks its lists itself
else py -m scripts.research.a.check_jobs --lists "$LISTS" >&2; fi
if [ $go = 1 ] && [[ "$phase" =~ ^(start|all|setup|wave1)$ ]] && [ -n "$(squeue -h -u "$USER" -o %j | grep "^p14-a-v4-" || true)" ]; then
    echo "Jobs of track A are waiting or running already: squeue -u $USER. Nothing was submitted; \`continue\` and \`more\` add to them." >&2; exit 2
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
    local command=(sbatch --parsable ${P14_ACCOUNT:+--account="$P14_ACCOUNT"} --output="$logs/%x-%A_%a.out" --requeue --kill-on-invalid-dep=yes ${after:+--dependency="$after"} ${extra[@]+"${extra[@]}"} "$here/$script" "$@")
    if [ $go = 0 ]; then echo "${command[*]}" >&2; echo "<$name>"; return; fi
    id=$("${command[@]}" | cut -d';' -f1); [ -n "$id" ] || return 1
    echo "$id $name" >> "$sent"; echo "$id"
}
away=$(bad_nodes)
gpu_nodes=(--partition="$partition" --cpus-per-task="$cpus" --exclude="$away")
upto() {  # upto N: the lists of waves 1 to N, of V4 and of V3.1, as the pools take them. Sets `work`
    local n new="" old=""
    for ((n = 1; n <= $1; n++)); do new+=",$LISTS/wave$n.jsonl" old+=",$LISTS/v31/wave$n.jsonl"; done
    work=("$V4=${new#,}" "$V31=${old#,}")
}
extra=() work=() pilot="" physics="" gpu="" tables=""
echo "left out: $away" >&2

prepare() {  # check, caches, lists, pilot: each only if the one before it succeeded
    local a b
    extra=(--exclude="$away"); a=$(send check "" check.sbatch)
    extra=("${gpu_nodes[@]}"); b=$(send cache "afterok:$a" cache.sbatch)
    extra=(); lists=$(send lists "afterok:$b" lists.sbatch)
    extra=("${gpu_nodes[@]}"); pilot=$(send pilot "afterok:$lists" pilot.sbatch)
    echo "check $a, cache $b, lists $lists, pilot $pilot"
}
wave1() {  # physical processes, then N GPUs until the wave is finished, then the forecasts of V3.1 and the tables. Sets `physics`, `gpu`
    local b c mine
    upto 1; mine=("${work[@]}"); upto 4
    extra=(); physics=$(send physics-1 "${lists:+afterok:$lists}" cpu_pool.sbatch --only physics "${mine[@]}"); b=$(send physics-2 "afterany:$physics" cpu_pool.sbatch --only physics "${work[@]}")
    extra=("${gpu_nodes[@]}" --array="0-$((cards - 1))"); gpu=$(send wave1 "afterany:$physics${pilot:+,afterok:$pilot}" gpu_pool.sbatch auto --until "${mine[0]}" --until "${mine[1]}" "${work[@]}")
    extra=(); c=$(send forecasts-v31-wave1 "afterany:$gpu" cpu_pool.sbatch "${mine[@]}")
    echo "wave 1: physical processes $physics, those of the rows that fill its cards $b, rows on GPUs $gpu, forecasts of V3.1 $c"
    finish "afterany:$c"
}
rest() {  # rest ROUNDS WAVES: what is left of waves 1 to WAVES, one after the other. Behind wave 1 if that is in this chain. Sets `tables`
    local n a c d after wide=()
    upto "$2"
    [ "$2" = 4 ] || wide=(--array=0-3)
    after=""; if [ -n "$physics" ]; then after="afterany:$physics"; elif [ -n "$lists" ]; then after="afterok:$lists"; fi
    extra=(${wide[@]+"${wide[@]}"}); a=$(send physics "$after" cpu_pool.sbatch --only physics "${work[@]}")
    after="afterany:$a${gpu:+:$gpu}"
    echo "all other physical processes $a"
    for ((n = 1; n <= $1; n++)); do
        extra=("${gpu_nodes[@]}" --array="0-$((cards - 1))"); d=$(send "rows-$n" "$after" gpu_pool.sbatch auto "${work[@]}")
        extra=(${wide[@]+"${wide[@]}"}); c=$(send "forecasts-v31-$n" "afterany:$d" cpu_pool.sbatch "${work[@]}")
        echo "round $n: rows on GPUs $d, forecasts of V3.1 $c"
        [ "$n" = "$1" ] || { extra=(); echo "tables after round $n: $(send "score-$n" "afterany:$c" score.sbatch "$2")"; }
        after="afterany:$d"    # the next round of GPUs does not wait for processors
    done
    tables="afterany:$c"
}
studies() {  # studies DEPENDENCY. What is stored is skipped, so the second job finishes what the first had no time for. Sets `tables`
    local a b
    extra=(); a=$(send studies "$1" studies_v31.sbatch); b=$(send studies-2 "afterany:$a" studies_v31.sbatch)
    echo "studies of V3.1 $a $b"
    tables="afterany:$b"
}
finish() {  # finish DEPENDENCY [WAVES]: scores and tables of waves 1 to WAVES (4), then the archive
    local a b
    extra=(); a=$(send score "$1" score.sbatch "${2:-4}"); b=$(send pack "afterany:$a" pack.sbatch)
    echo "scores and tables $a, archive $b"
}

if [[ "$phase" =~ ^(wave1|continue|more|extend)$ ]]; then
    if chosen=$(py -m wp12_research.v4.pilot --choose "$P14_STATE/v4/pilot/$partition"); then echo "from the pilot, rows per card, recompute, MPS: $chosen" >&2
    elif [ "$phase" = continue ] && [ -f "$kept" ]; then echo "The pilot is not finished yet; every job reads its choice when it starts." >&2
    else exit 2; fi
fi
if [ $go = 1 ] && [[ "$phase" =~ ^(start|all|wave1|continue)$ ]]; then mkdir -p "$P14_STATE/v4"; echo "$partition" > "$kept"; fi
[[ ! "$phase" =~ ^(continue|extend)$ ]] || gpu=$(queued p14-a-v4-gpu)    # behind the cards that are in the queue: two chains would share them
case "$phase" in
    setup) prepare;;
    start) prepare; wave1;;
    wave1) wave1;;
    continue) rest "$rounds" 4; finish "$tables";;
    all) prepare; wave1; rest "$rounds" 4; finish "$tables";;
    more) rest 1 4; finish "$tables";;
    extend) rest "$rounds" 5; studies "$tables"; finish "$tables" 5;;
    score) finish "";;
esac
[ $go = 1 ] || echo "Nothing was submitted." >&2
