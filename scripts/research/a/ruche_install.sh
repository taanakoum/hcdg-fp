#!/bin/bash
# Installs track A on Ruche from the package that scripts/research/a/package_ruche.py makes. Runs on the login node: it copies, unpacks and installs, and
# computes nothing. It can be started again at any time; what is done already is left alone. Submits nothing.
#   bash install.sh [--no-environment]      the option leaves the Python environment as it is
#
# Bash does not stop at a failure inside "a && b" or before "||", so every check below says itself what happens when it fails.
# Everything goes to $WORKDIR/p14-a: repo (code), env (Python), data, weights, state (results). Nothing of WP09 is read or changed.
set -euo pipefail
trap 'c=$?; [ $c = 0 ] || echo "STOPPED with code $c. Repair what is named above and start the installer again." >&2' EXIT
[ -n "${WORKDIR:-}" ] || export WORKDIR="/workdir/$USER"
package=$(cd "$(dirname "$0")" && pwd) home="$WORKDIR/p14-a" branch=repair/a-v4-ruche-plan
site="${P14_SITE:-$HOME/p14-a-site.sh}"
step() { echo; echo "== $*"; }
fail() { echo "NOT READY: $*" >&2; exit 2; }
[ -d "$WORKDIR" ] || fail "no folder $WORKDIR; set WORKDIR first"

step "1/6 the package"
cd "$package"
[ -s SHA256SUMS ] || fail "SHA256SUMS is missing or empty; copy the package again"
for part in p14-a.bundle hmm-model.bundle nonastreda.tar weights.tar; do grep -q " [ *]\{0,1\}$part\$" SHA256SUMS || fail "$part is not listed in SHA256SUMS; copy the package again"; done
sha256sum -c --quiet SHA256SUMS || fail "a file of the package differs from the one that was packed; copy it again"
echo "every file is as it was packed"
cd - > /dev/null

step "2/6 code"
mkdir -p "$home/state/logs"
if [ -d "$home/repo/.git" ]; then
    [ -z "$(git -C "$home/repo" status --porcelain)" ] || { echo "$home/repo has uncommitted changes; look at them first: git -C $home/repo status" >&2; exit 2; }
    git -C "$home/repo" fetch -q "$package/p14-a.bundle" "$branch" || fail "the bundle cannot be read"
    git -C "$home/repo" merge -q --ff-only FETCH_HEAD || fail "$home/repo has gone another way than the package; look at it: git -C $home/repo log --oneline -5"
else
    git clone -q -b "$branch" "$package/p14-a.bundle" "$home/repo"
fi
expected=$(git -C "$home/repo" bundle list-heads "$package/p14-a.bundle" "refs/heads/$branch" | awk '{print $1}')
[ -n "$expected" ] && [ "$(git -C "$home/repo" rev-parse HEAD)" = "$expected" ] || fail "installed commit differs from bundled release"
git -C "$home/repo" config submodule.external/HMM-model.url "$package/hmm-model.bundle"
git -C "$home/repo" -c protocol.file.allow=always submodule update --init -q
want=$(git -C "$home/repo" ls-tree HEAD external/HMM-model | awk '{print $3}')
[ "$(git -C "$home/repo/external/HMM-model" rev-parse HEAD)" = "$want" ] || { echo "the submodule is not at $want" >&2; exit 2; }
packed=$(git ls-remote "$package/p14-a.bundle" "refs/heads/$branch" | cut -f1)
[ -n "$packed" ] && [ "$(git -C "$home/repo" rev-parse HEAD)" = "$packed" ] || fail "$home/repo is not at the packed commit ${packed:-(none found)}"
echo "code $packed, HMM-model $want"

unpack() {  # unpack ARCHIVE FOLDER: once per content of the archive
    local mark="$2/.unpacked-$(basename "$1")" sum
    sum=$(grep " $(basename "$1")\$" "$package/SHA256SUMS" | cut -c1-64)
    [ "$(cat "$mark" 2>/dev/null)" != "$sum" ] || { echo "$2 is there already"; return; }
    mkdir -p "$2" || fail "cannot make $2"
    tar -xf "$1" -C "$2" || fail "$1 was not unpacked completely; is the disk full?"
    echo "$sum" > "$mark"    # only behind a complete archive
    echo "$(find "$2" -type f | wc -l) files in $2"
}
step "3/6 raw data"
unpack "$package/nonastreda.tar" "$home/data/raw"

step "4/6 weights of Mantis, DINOv2 and Qwen3"
unpack "$package/weights.tar" "$home/weights"

step "5/6 Python environment (10 to 20 minutes the first time)"
python="$home/env/bin/python" lock="$home/repo/envs/research/a/requirements-linux.lock"
if [ "${1:-}" = --no-environment ]; then
    echo "left as it is"
else
    if [ ! -x "$python" ]; then
        set +eu; [ -f /etc/profile ] && source /etc/profile
        module load "${CONDA_MODULE:-anaconda3/2023.09-0/none-none}" || { echo "module avail anaconda shows other names; then CONDA_MODULE=<name> bash install.sh" >&2; exit 2; }
        set -eu
        conda create -y -q -p "$home/env" python=3.11
    fi
    if [ "$(cat "$home/env/.lock" 2>/dev/null)" != "$(sha256sum < "$lock")" ]; then
        PYTHONNOUSERSITE=1 "$python" -m pip install --no-cache-dir --only-binary :all: -r "$lock"
        sha256sum < "$lock" > "$home/env/.lock"
    fi
    "$python" -c 'import torch; print("torch", torch.__version__, "built for CUDA", torch.version.cuda, "(no GPU on a login node is normal)")'
fi

step "6/6 settings and a last look"
if [ -f "$site" ]; then
    echo "$site is kept. Compare it: diff $site $home/repo/jobs/research/a/v4/site.example.sh"
else
    cp "$home/repo/jobs/research/a/v4/site.example.sh" "$site"
    echo "written: $site"
fi
cd "$home/repo"
set +eu; source jobs/research/a/v4/env.sh; set -eu    # the profile of the system may return an error that means nothing; env.sh itself ends the script with a message
for part in forces_xyz_raw.mat tool chip work; do [ -e "$HCDG_RAW/$part" ] || fail "raw data: $HCDG_RAW/$part is missing"; done
echo "raw data $HCDG_RAW"
HF_HUB_OFFLINE=1 py -c 'from wp12_research import encoders; [print("weights", n, encoders.files(n)) for n in encoders.registry()]' || fail "the weights of an encoder are missing or damaged"
py -m scripts.research.a.check_jobs || fail "a job file has a problem, named above"

echo
echo "INSTALLED. Now read what would be submitted, then submit it:"
echo "  cd $home/repo"
echo "  bash jobs/research/a/v4/submit.sh all"
echo "  bash jobs/research/a/v4/submit.sh --submit all"
