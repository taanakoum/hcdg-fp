#!/bin/bash
# The studies of the V3.1 control on processors, one process per core: made-up worlds with declared truth, then six studies on the fitted main candidate of every
# split. What is stored already is skipped, so the same job may be submitted again until it says STUDIES COMPLETE.
#   studies_v31.sbatch [COHORTS] [TOOLS]      cohorts per check and training tools per cohort, 10 and 10
#SBATCH --job-name=p14-a-v4-studies
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
begin
stage_in
export list="$LISTS/v31/primary.jsonl" V31 cohorts=${1:-10} tools=${2:-10} logs="$P14_STATE/logs/studies-$SLURM_JOB_ID"
mkdir -p "$logs"
py - "$list" > "$TMPDIR/tasks" <<'PY'
import os
import sys
from pathlib import Path

from p14_common import manifests
from wp12_research.worlds import CHECKS
done = Path(os.environ["P14_STATE"]) / "studies"
rows = [(n, r) for n, r in enumerate(manifests.read_rows(sys.argv[1])) if r.candidate == "full" and r.seed == 17 and r.scenario.split("+")[0] == "natural"]
for name, stage in dict(convergence="filter", uncertainty="uncertainty", conditioning="conditioning", explain="explain", probes="probes", resolution="resolution").items():
    for n, r in rows:
        if not (done / f"{name}-{r.run_id}.json").exists() and manifests.get_status(done.parent / "runs" / r.run_id)["status"] == "SUCCEEDED":
            print(stage, n)
for w in dict.fromkeys(c.world.name for c in CHECKS.values()):
    print("simulate", w)
PY
echo "$(wc -l < "$TMPDIR/tasks") parts are left"
part() {
    if [ "$1" = simulate ]; then
        set -- "$1" "$2" --row "$cohorts" --sizes "$tools" --tool "$2"
    else
        set -- "$1" "$2" --manifest "$list" --row "$2" --device cpu
    fi
    local name="$1-$2" stage="$1"; shift 2
    "$PROJECT14_PYTHON" -B -m wp12_research.run --config "$V31" --stage "$stage" --threads 1 "$@" > "$logs/$name.txt" 2>&1 || { echo "FAILED $name: $logs/$name.txt"; return 1; }
    echo "done $name after $SECONDS s"
}
export -f part
xargs -a "$TMPDIR/tasks" -P "$SLURM_CPUS_PER_TASK" -L 1 bash -c 'part "$@"' part || { echo "some parts failed" >&2; exit 1; }
py -m wp12_research.run --config "$V31" --stage simulate --row "$cohorts" --sizes "$tools" --threads 4    # everything is stored: gathers the table
echo "STUDIES COMPLETE $(date)"
