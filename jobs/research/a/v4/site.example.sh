# Paths of one Ruche account. Copy to $HOME/p14-a-site.sh and adapt; jobs start with an empty environment and read it from there.
export WORKDIR="${WORKDIR:-/workdir/$USER}"
export PROJECT14_PYTHON="$WORKDIR/p14-a/env/bin/python"   # the environment of track A, never the cluster's p14
export P14_STATE="$WORKDIR/p14-a/state"                   # everything that is written
export P14_DATA="$WORKDIR/p14-a/data"                     # raw data of the package; $WORKDIR/p14_data holds those of WP09
export HF_HOME="$WORKDIR/p14-a/weights"                   # weights of the package, compared with their digests when they are opened
# export P14_ACCOUNT=...                                  # only if your project has to be named (sbatch --account)
