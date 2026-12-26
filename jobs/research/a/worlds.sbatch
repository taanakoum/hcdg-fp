#!/bin/bash
# Synthetic worlds with declared truth (protocol, addition 25), one world per array element, on processors only. Finished cohorts are skipped.
#   sbatch --array=0-12 jobs/research/a/worlds.sbatch configs/research/a/full.yaml 10 10        cohorts per check, training tools per cohort
# After all elements: the same command with --array=99 only gathers the table.
#SBATCH --job-name=p14-a-worlds
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --signal=TERM@120
set -euo pipefail
[ "$#" -eq 3 ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "usage: sbatch --array=... worlds.sbatch CONFIG COHORTS TOOLS" >&2; exit 2; }
cd "$SLURM_SUBMIT_DIR"
source jobs/research/a/env.sh
worlds=($("$PROJECT14_PYTHON" -B -c "from wp12_research.worlds import CHECKS; print(*dict.fromkeys(c.world.name for c in CHECKS.values()))"))
run=(srun "$PROJECT14_PYTHON" -B -m wp12_research.run --config "$1" --stage simulate --row "$2" --sizes "$3" --threads "$SLURM_CPUS_PER_TASK")
if [ "$SLURM_ARRAY_TASK_ID" = 99 ]; then exec "${run[@]}"; fi
[ "$SLURM_ARRAY_TASK_ID" -lt "${#worlds[@]}" ] || { echo "there are only ${#worlds[@]} worlds: ${worlds[*]}" >&2; exit 0; }
echo "world ${worlds[$SLURM_ARRAY_TASK_ID]} on $(hostname), commit $(git rev-parse HEAD), $(date)"
"${run[@]}" --tool "${worlds[$SLURM_ARRAY_TASK_ID]}"
echo "finished $(date)"
