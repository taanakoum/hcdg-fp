# Environment of the V4 jobs. Sourced from the root of the repository by every script of this folder, never executed on its own.
set +u; [ -f /etc/profile ] && source /etc/profile; set -u    # jobs with --export=NONE start without it
site="${P14_SITE:-$HOME/p14-a-site.sh}"
[ -f "$site" ] || { echo "$site is missing: copy jobs/research/a/v4/site.example.sh there and set your paths" >&2; exit 2; }
source "$site"
node_tmp="${TMPDIR:-/tmp}"      # local disk of the node, emptied by Slurm when the job ends
source jobs/research/a/env.sh   # checks the paths; caches of tools go to $P14_STATE
export TMPDIR="$node_tmp" PYTHONPATH="$PWD" PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1    # many processes per card, one thread each
V31=configs/research/a/registered.yaml V4=configs/research/a/v4/full.yaml LISTS="$P14_STATE/v4/now"    # now: link to the lists of the present commit
py() { "$PROJECT14_PYTHON" -B "$@"; }

begin() {
    echo "job ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-none}}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID} on $(hostname), partition ${SLURM_JOB_PARTITION:-none}, commit $(git rev-parse HEAD), $(date)"
    find . -maxdepth 1 -type f -empty -name 'tmp????????' -mmin +1 -delete    # empty leftovers of a killed Python; seen on the laptop, and they would stop the whole chain here
    [ -z "$(git status --porcelain)" ] || { echo "the checkout has uncommitted changes:" >&2; git status --short >&2; exit 2; }
}

slurm_states() {  # how every job of this track ended, with run time and memory, for the archive (V4, III.2)
    mkdir -p "$P14_STATE/pools"
    sacct -P -u "$USER" -S "$(date -d '60 days ago' +%F)" --format=JobID,JobName,Partition,State,ExitCode,Elapsed,TotalCPU,MaxRSS,NodeList > "$P14_STATE/pools/slurm.txt" || echo "sacct gives nothing here; how the jobs ended stands in their logs only" >&2
}

stage_in() {  # features on the local disk of the node: many small reads of many processes never reach the shared file system
    local size free
    local part parts=(features trunk extras)
    size=0; for part in "${parts[@]}"; do [ ! -d "$P14_STATE/cache/$part" ] || size=$((size + $(du -skL "$P14_STATE/cache/$part" | cut -f1))); done
    free=$(df -Pk "$TMPDIR" | awk 'NR == 2 {print $4}')
    if [ "$size" -gt 0 ] && [ "$free" -gt $((size * 5 / 4)) ]; then
        mkdir -p "$TMPDIR/p14-cache"
        for part in "${parts[@]}"; do [ ! -d "$P14_STATE/cache/$part" ] || cp -rL "$P14_STATE/cache/$part" "$TMPDIR/p14-cache/"; done
        export P14_CACHE="$TMPDIR/p14-cache"
        echo "$((size / 1024)) MB of features on the local disk after ${SECONDS} s"
    else
        echo "features are read from the shared file system: $((size / 1024)) MB needed, $((free / 1024)) MB free on $TMPDIR"
    fi
}

bad_nodes() {  # the nodes to keep away from, for --exclude: those of the repository, those that a job has found, and $P14_BAD_NODES of the site file
    { cat jobs/research/a/v4/bad_nodes.txt; cat "$P14_STATE/bad_nodes.txt" 2>/dev/null || true; tr ',' '\n' <<< "${P14_BAD_NODES:-}"; } | sed 's/#.*//' | tr -d ' \t\r' | grep . | sort -u | paste -sd, -
}

bad_node() {  # this card does not work: write the node down, keep every waiting GPU job of this track away from it, and give this job back to the queue for another one
    local node="${SLURMD_NODENAME:-$(hostname -s)}" id away
    echo "$node  # $(date '+%d %b %Y %H:%M') job ${SLURM_JOB_ID:-none} ${SLURM_JOB_NAME:-}" >> "$P14_STATE/bad_nodes.txt"
    away=$(bad_nodes)
    for id in $(squeue -h -r -u "$USER" -t PD -o "%i %j %P" 2>/dev/null | awk '$2 ~ /^p14-a-v4-/ && $3 ~ /^gpu/ {sub(/_.*/, "", $1); print $1}' | sort -u); do
        scontrol update JobId="$id" ExcNodeList="$away" || echo "job $id may still land on $node" >&2
    done
    # a running job cannot change where it may run. It is held, a small job changes that and lets it go; its number stays, and so does everything that waits for it
    if [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ] && [ -n "${SLURM_JOB_ID:-}" ]; then
        id=$SLURM_JOB_ID
        if sbatch ${P14_ACCOUNT:+--account="$P14_ACCOUNT"} --job-name=p14-a-v4-again --partition=cpu_short --time=00:10:00 --cpus-per-task=1 --mem-per-cpu=1G --output="$P14_STATE/logs/%x-%j.out" --export=NONE \
            --wrap ". /etc/profile; for n in 1 2 3 4 5 6 7 8 9 10; do sleep 15; scontrol update JobId=$id ExcNodeList=$away && scontrol release $id && exit 0; done; exit 1"; then
            echo "$node is left out from now on; this job goes back to the queue" >&2
            scontrol requeuehold "$id" && sleep 120    # Slurm ends this script
        fi
    fi
    echo "$node is left out from now on. This job is not sent again by itself: submit.sh --submit more" >&2
    exit 3
}

start_mps() {  # lets the processes of this job run their kernels at the same time; belongs to this job alone
    export CUDA_MPS_PIPE_DIRECTORY="$TMPDIR/p14-mps" CUDA_MPS_LOG_DIRECTORY="$TMPDIR/p14-mps-log"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d || { unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; echo "MPS does not start here; going on without it" >&2; return 1; }
    trap stop_mps EXIT
}

stop_mps() {
    [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ] || return 0
    echo quit | nvidia-cuda-mps-control > /dev/null 2>&1 || true
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
}
