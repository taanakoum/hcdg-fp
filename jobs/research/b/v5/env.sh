# Environment of the V5 jobs. Everything of the track, and the folder on the disk of the node, which SLURM empties when the job ends.
NODE_DISK="${TMPDIR:-/tmp}"
source jobs/research/b/env.sh || return 1
export PYTORCH_NVML_BASED_CUDA_CHECK=1        # asking for a GPU must not open it: the processes of a farm are forked
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
V5_CONFIG="${V5_CONFIG:-configs/research/b/v5/full.yaml}"
V5_OUT="${V5_OUT:-$P14_STATE/v5}"
mkdir -p "$V5_OUT"

# Data and tokens on the disk of the node: thousands of small random reads do not go over the network then. Without room the shared folder is used.
near() {
    local need have to="$NODE_DISK/p14-b"
    need=$(du -sk "$P14_STATE/data" "$P14_STATE/cache/tokens" "$P14_EXTRACTED" "$P14_WINDOWS" "$P14_COMMON_CACHE" "$HCDG_RAW" 2>/dev/null | awk '{s += $1} END {print s}')
    have=$(df -Pk "$NODE_DISK" | awk 'NR == 2 {print $4}')
    if [ -z "${SLURM_JOB_ID:-}" ] || [ "$NODE_DISK" = /tmp ] || [ "$((need + need / 5))" -gt "$have" ]; then echo "data stay on the shared disk ($((need / 1048576)) GB, $((have / 1048576)) GB free on the node)"; return 0; fi
    mkdir -p "$to/cache" || return 0
    if cp -r "$P14_STATE/data" "$to/data" && cp -r "$P14_STATE/cache/tokens" "$to/cache/tokens" && cp -r "$P14_EXTRACTED" "$to/extracted" && cp -r "$P14_WINDOWS" "$to/windows" \
        && cp -r "$P14_COMMON_CACHE" "$to/common" && cp -r "$HCDG_RAW" "$to/raw"; then
        export P14_STATE="$to" P14_EXTRACTED="$to/extracted" P14_WINDOWS="$to/windows" P14_COMMON_CACHE="$to/common" HCDG_RAW="$to/raw"
        echo "$((need / 1048576)) GB copied to $to"
    else
        echo "copying to the node failed: the shared disk is used"
    fi
}

# Several processes compute at once instead of taking turns. If the service does not start, they take turns.
mps() {
    command -v nvidia-cuda-mps-control >/dev/null || { echo "no MPS on this node"; return 0; }
    export CUDA_MPS_PIPE_DIRECTORY="$NODE_DISK/mps-$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$NODE_DISK/mps-log-$SLURM_JOB_ID"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if nvidia-cuda-mps-control -d && python -B -c "import torch; torch.ones(8, device='cuda').sum().item()"; then echo "MPS is on"; else mps_off; echo "MPS did not start: processes take turns"; fi
}
mps_off() {
    [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ] && echo quit | nvidia-cuda-mps-control >/dev/null 2>&1
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
}
