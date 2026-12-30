# Environment of every track B job on Ruche. Sourced inside a job or in a terminal: source jobs/research/b/env.sh
# Follows what the earlier Project 14 jobs learned: `module load` and `source activate`, never `conda init`; compute nodes are offline.
CONDA_MODULE="${CONDA_MODULE:-anaconda3/2023.09-0/none-none}"   # check: module avail anaconda
B_ENV="${B_ENV:-p14-b}"                                        # its own environment, never `p14`

type module >/dev/null 2>&1 || source /etc/profile
module purge
module load "$CONDA_MODULE"
source activate "$B_ENV"
[ -n "${WORKDIR:-}" ] || { echo "WORKDIR is not set" >&2; return 1 2>/dev/null || exit 1; }

export P14_STATE="${P14_STATE:-$WORKDIR/p14-b/state}"           # data, tokens, runs, logs
export P14_EXTRACTED="${P14_EXTRACTED:-$P14_STATE/extracted}"
export P14_WINDOWS="${P14_WINDOWS:-$P14_STATE/windows}"
export P14_COMMON_CACHE="${P14_COMMON_CACHE:-$P14_STATE/common}"
export HCDG_RAW="${HCDG_RAW:-$P14_STATE/raw}"
export HF_HOME="${HF_HOME:-$WORKDIR/hf_cache}" HF_HUB_CACHE="${HF_HUB_CACHE:-$WORKDIR/hf_cache/hub}"
export TMPDIR="$P14_STATE/tmp" XDG_CACHE_HOME="$P14_STATE/cache/xdg" TORCH_HOME="$P14_STATE/cache/torch"
export TRITON_CACHE_DIR="$P14_STATE/cache/triton" TORCHINDUCTOR_CACHE_DIR="$P14_STATE/cache/inductor"
mkdir -p "$TMPDIR" "$P14_STATE/logs"
if [ -n "${SLURM_JOB_ID:-}" ]; then export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONUTF8=1 GIT_OPTIONAL_LOCKS=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
B_THREADS="${B_THREADS:-2}"
export OMP_NUM_THREADS="$B_THREADS" MKL_NUM_THREADS="$B_THREADS" OPENBLAS_NUM_THREADS="$B_THREADS"

# One line about the GPU, and a stop if it cannot be used: the name of the node is needed for `--exclude`
gpu_or_stop() {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    python -B -c "import torch; x = torch.randn(512, 512, device='cuda'); assert torch.isfinite(x @ x.T).all(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" \
        || { echo "BAD GPU NODE: $(hostname)" >&2; exit 3; }
}

# Tracked files as they were committed: a mark names a commit, and what runs has to be that commit. The submodule is compared by its commit alone.
unchanged() {
    git diff --quiet --ignore-submodules=dirty HEAD -- || { echo "tracked files differ from the commit: commit or undo that first" >&2; return 1; }
}
# Nothing runs before v5/check.sbatch has passed with this code. The two files that the profile fills in may have changed since then; they are no part of the identity of a fit.
checked_or_stop() {
    local mark
    unchanged || exit 4
    for mark in "$P14_STATE"/checks/*; do
        [ -f "$mark" ] || continue
        if git diff --quiet --ignore-submodules=dirty "$(basename "$mark")" HEAD -- . ':(exclude)configs/research/b/v5/arms.yaml' ':(exclude)configs/research/b/v5/hardware.yaml' 2>/dev/null; then echo "checked: $(cat "$mark")"; return 0; fi
    done
    echo "NOT CHECKED: no passed jobs/research/b/v5/check.sbatch for commit $(git rev-parse --short HEAD)" >&2; exit 4
}
