#!/bin/bash
# The job lists of V3.1 and V4 for the present commit, and the link `now` to them. Needs the feature stores: their digest is part of every row.
#SBATCH --job-name=p14-a-v4-lists
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
cd "$SLURM_SUBMIT_DIR" || exit 2
source jobs/research/a/v4/env.sh
set -euo pipefail
begin
py -m wp12_research.run --config "$V4" --stage manifest --out "$P14_STATE/v4" | tee "$P14_STATE/v4/lists.txt"
folder=$(py -c 'import json, sys; print(json.loads(open(sys.argv[1]).read())["folder"])' "$P14_STATE/v4/lists.txt")
py -m wp12_research.run --config "$V31" --stage prepare --out "$folder/v31"
ln -sfn "$folder" "$LISTS"
py -m scripts.research.a.check_jobs --lists "$LISTS"
echo "LISTS COMPLETE $LISTS -> $folder"
