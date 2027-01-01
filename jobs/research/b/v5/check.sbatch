#!/bin/bash
# First job of a commit, after the tokens: does the GPU compute what the CPU computes, do all tests pass, is every line of the plan answered by one of them (`plan`: a skipped test is no answer),
# and does the whole campaign run in small on the real recordings, with every arm and every stage up to the audits and the tables? Only if all of it is so the commit gets its mark, and
# without a mark no later job starts (`checked_or_stop`).
# The rehearsal belongs to the commit: submitted again, it goes on where it stopped and tries what had failed once more.
#SBATCH --job-name=p14-b-v5-check
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=ruche-gpu13,ruche-gpu16
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/b/v5/env.sh || exit 2
set -uo pipefail
commit=$(git rev-parse HEAD) || exit 2
echo "job $SLURM_JOB_ID on $(hostname), $(date), commit $commit"
unchanged || exit 2
gpu_or_stop
MARKS="$P14_STATE/checks" LOG="$P14_STATE/reports/check-$SLURM_JOB_ID" OUT="$P14_STATE/rehearsal/${commit:0:12}"   # on the shared disk, also after `near`
mkdir -p "$MARKS" "$LOG/tests" "$OUT"
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)}"
names=() codes=()
step() { local name=$1 code; shift; echo "== $name, $(date)"; "$@" > "$LOG/$name.log" 2>&1; code=$?; names+=("$name"); codes+=("$code"); echo "   exit $code"; }
tests() {   # on the CPU, every file in a process of its own, six at a time; the exit code is not 0 if one of them fails. A test that stands still for 10 minutes says where, a file ends after 90
    find tests/research/b -name 'test_*.py' | sort | CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 xargs -P 6 -I{} bash -c 'timeout 90m python -B -m pytest -q --import-mode=importlib -p no:cacheprovider -o faulthandler_timeout=600 --junitxml "$2/$(basename "$1" .py).xml" "$1" > "$2/$(basename "$1" .py).log" 2>&1; e=$?; echo "$1: exit $e"; exit $((e > 0))' _ {} "$LOG/tests"
}
rehearse() { python -B -m wp13_evidence.run --config "configs/research/b/v5/$1.yaml" --stage "$2" --out "$OUT" --device cuda --require-cuda "${@:3}"; }

step gpu python -B -m scripts.research.b.gpu_check --out "$LOG/gpu"
if [ "${codes[0]}" = 0 ]; then
    step gpu_v5 python -B -m scripts.research.b.gpu_check_v5 --out "$LOG/gpu"
    step tests tests
    step plan python -B -m scripts.research.b.plan_check --results "$LOG/tests"
    near
    step preflight rehearse rehearsal preflight
    step rehearsal rehearse rehearsal fixture --workers 8 --threads 1 --retry
    step transfer rehearse rehearsal-transfer fixture --workers 8 --threads 1 --retry
fi
echo; bad=0
for i in "${!names[@]}"; do
    printf '%-12s exit %s\n' "${names[i]}" "${codes[i]}"
    [ "${codes[i]}" = 0 ] || { bad=1; tail -n 40 "$LOG/${names[i]}.log"; }
done
[ -f "$LOG/tests.log" ] && grep -v ': exit 0$' "$LOG/tests.log"
if [ "$bad" = 0 ] && [ "${#names[@]}" = 7 ]; then echo "job $SLURM_JOB_ID, $(date), $LOG" > "$MARKS/$commit"; echo "PASSED: commit $commit may be used"; else echo "NOT PASSED: read the logs in $LOG. No later job starts with this commit"; bad=1; fi
echo "finished $(date)"
exit "$bad"
