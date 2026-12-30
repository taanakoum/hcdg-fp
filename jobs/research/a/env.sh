# Environment of the track A jobs on Ruche. Sourced by the job scripts, never executed on its own.
#
# Set once, before submitting (nothing is guessed):
#   PROJECT14_PYTHON  full path of the Python of the track A environment (envs/research/a/README.md). Never the cluster's p14 environment.
#   P14_STATE         folder for everything that is written, for example $WORKDIR/p14-a/state
#   P14_DATA          raw data (default $WORKDIR/p14_data)
#   HCDG_RAW          raw Nonastreda files (default $P14_DATA/raw/nonastreda, where the runs of WP09 have them too)
#   P14_EXTRACTED     extracted MATWI and NASA data (default $P14_DATA/extracted)

: "${PROJECT14_PYTHON:?set the full path of the Python of the track A environment}"
: "${P14_STATE:?set the folder for results; they never go into the repository}"
case "$PROJECT14_PYTHON" in */envs/p14/*) echo "The p14 environment belongs to WP09. Use the track A environment." >&2; exit 2;; esac
if [ -z "${WORKDIR:-}" ]; then echo "WORKDIR is not set" >&2; exit 2; fi
export P14_DATA="${P14_DATA:-$WORKDIR/p14_data}" P14_EXTRACTED="${P14_EXTRACTED:-${P14_DATA:-$WORKDIR/p14_data}/extracted}"
export HCDG_RAW="${HCDG_RAW:-$P14_DATA/raw/nonastreda}"
export HF_HOME="${HF_HOME:-$WORKDIR/hf_cache}"
[ -z "${SLURM_JOB_ID:-}" ] || export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # compute nodes have no internet; the weights are fetched beforehand
export TMPDIR="$P14_STATE/tmp" XDG_CACHE_HOME="$P14_STATE/cache/xdg" TORCH_HOME="$P14_STATE/cache/torch"
export TRITON_CACHE_DIR="$P14_STATE/cache/triton" TORCHINDUCTOR_CACHE_DIR="$P14_STATE/cache/inductor"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

need_gpu() {  # stops the job, naming the node, when the GPU cannot be used: there is no silent fallback to the processor
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    "$PROJECT14_PYTHON" - <<'PY' || { echo "BAD GPU NODE: $(hostname)" >&2; exit 3; }
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA required"
x = torch.randn(512, 512, device="cuda", dtype=torch.float64)
assert torch.isfinite(x @ x.T).all()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
}
