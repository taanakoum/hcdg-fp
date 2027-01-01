#!/bin/bash
# Everything that comes before the campaign, in one job and on one GPU: the tokens, the check, the profile. Three jobs would wait three times in the queue.
# Each part is the job file of the same name and can still be submitted alone. A part that fails ends this job. Submitted again, every part goes on where it stopped.
#SBATCH --job-name=p14-b-v5-start
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=ruche-gpu13,ruche-gpu16
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
( source jobs/research/b/env.sh || exit 2; gpu_or_stop ) || exit $?   # in a shell of its own: every part sets its own folders
commit=$(git rev-parse HEAD) || exit 2
for part in jobs/research/b/tokens.sbatch jobs/research/b/v5/check.sbatch jobs/research/b/v5/profile.sbatch; do
    [ "$part" = jobs/research/b/v5/check.sbatch ] && [ -f "${P14_STATE:-$WORKDIR/p14-b/state}/checks/$commit" ] && { echo "== $part has passed for this commit already"; continue; }
    echo "== $part, $(date)"
    bash "$part" || { code=$?; echo "STOPPED: $part ended with exit $code"; exit "$code"; }
done
echo "READY: the hours of the campaign stand above; its start needs the owner's approval"
