# Paths of one Ruche account. Copy to $HOME/p14-a-site.sh and adapt; jobs start with an empty environment and read it from there.
export WORKDIR="${WORKDIR:-/workdir/$USER}"
export PROJECT14_PYTHON="$WORKDIR/p14-a/env/bin/python"   # the environment of track A, never the cluster's p14
export P14_STATE="$WORKDIR/p14-a/state"                   # everything that is written
export P14_DATA="$WORKDIR/p14_data"                       # raw data
export HF_HOME="$WORKDIR/hf_cache"                        # weights, fetched on the login node
# export P14_ACCOUNT=...                                  # only if your project has to be named (sbatch --account)
