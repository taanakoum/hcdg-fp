"""The scripts around the cluster jobs: what is wrong in a job file or list is named before anything is submitted, and results arrive as they left."""

import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest
from p14_common import manifests
from scripts.research.a import check_jobs, pack_results, package_ruche
from wp12_research.v4 import pilot

GOOD = (check_jobs.JOBS / "score.sbatch").read_text(encoding="utf-8")


def test_the_job_files_of_the_repository_are_sound():
    files = sorted(check_jobs.JOBS.glob("*.s*"))
    assert len(files) >= 11 and not [m for f in files for m in check_jobs.file_problems(f)]


@pytest.mark.parametrize("change, says", [
    (("--time=04:00:00", "--time=05:00:00"), "more than the 4 h"), (("#SBATCH --export=NONE\n", ""), "without export"), (("--export=NONE", "--export=ALL"), "shell of the submitter"),
    (("--cpus-per-task=40", "--cpus-per-task=64"), "processors"), (("--partition=cpu_med", "--partition=gpu"), "--gres"), (("begin\n", "begin\npip install torch\n"), "installs"),
    (("begin\n", "begin\nconda init bash\n"), "shell"), (("p14-a-v4-score", "scores"), "p14-a-")])
def test_a_damaged_job_file_is_named(tmp_path, change, says):
    assert change[0] in GOOD
    p = tmp_path / "x.sbatch"
    p.write_bytes(GOOD.replace(*change, 1).encode())
    assert any(says in m for m in check_jobs.file_problems(p)), check_jobs.file_problems(p)


def test_windows_line_ends_are_named(tmp_path):
    p = tmp_path / "x.sh"
    p.write_bytes(b"echo a\r\n")
    assert any("line ends" in m for m in check_jobs.file_problems(p))


def rows_in(root, code, broken=False, late=False):
    scope = dict(role="development", fit=[["x", "A"]], predict=[["x", "B"]], sealed=[], fold=0)
    a = manifests.RunRow("a", "physics", "c", scope, 17, candidate="full", code=code)
    b = manifests.RunRow("a", "synthetic", "c", scope, 17, candidate="a43", inputs=dict(upstream="u"), depends_on=(a.run_id,), code=code)
    c = manifests.RunRow("a", "forecast", "c", scope, 17, candidate="a43", inputs=dict(upstream="u"), depends_on=("0" * 16 if broken else b.run_id,), code=code)
    for n, v in {"wave1": [b] if late else [a, b, c], "wave2": [a, c] if late else [], "wave3": [], "wave4": [], "wave5": [], "v31/wave1": []}.items():
        manifests.write_rows(root / f"{n}.jsonl", v)
    return a, b, c


def test_lists_of_another_commit_or_with_a_lost_dependency_are_named(tmp_path):
    code = manifests.code_state(check_jobs.ROOT)["commit"]
    rows_in(tmp_path / "good", code), rows_in(tmp_path / "old", "1" * 40), rows_in(tmp_path / "broken", code, True)
    usual = {"the checkout has uncommitted changes"}
    assert set(check_jobs.list_problems(tmp_path / "good")[0]) <= usual
    assert any("another commit" in m for m in check_jobs.list_problems(tmp_path / "old")[0])
    rows_in(tmp_path / "late", code, late=True)
    assert any("wait for a later wave" in m for m in check_jobs.list_problems(tmp_path / "late")[0])
    assert any("no list holds" in m for m in check_jobs.list_problems(tmp_path / "broken")[0])
    assert "the phase `setup` writes them" in check_jobs.list_problems(tmp_path / "nowhere")[0][0]


def test_results_arrive_as_they_left_and_a_changed_archive_is_refused(tmp_path):
    state = tmp_path / "state"
    a, b, c = rows_in(state / "v4/lists/x", "0" * 40)
    for r, status in ((a, "SUCCEEDED"), (b, "FAILED"), (c, "SUCCEEDED")):
        manifests.set_status(state / "runs" / r.run_id, status, **({} if status == "SUCCEEDED" else dict(reason="made up")))
        manifests.write_atomic(state / "runs" / r.run_id / "fit.json", json.dumps(dict(checkpoints={"v4-joint": ["d1"]})))
    manifests.write_atomic(state / "runs" / c.run_id / "scores/natural-path.json", "{}")
    manifests.write_atomic(state / "runs" / c.run_id / "sealed/natural/seal.json", "{}")
    for d in ("d1", "d2"):
        manifests.write_atomic(state / "checkpoints/v4-joint" / d / "CHECKPOINT.json", json.dumps(dict(digest=d)))
        (state / "checkpoints/v4-joint" / d / "content.pt").write_bytes(d.encode())
    manifests.write_atomic(state / "v4/report/v4.md", "a page\n")
    goal, about, listed = pack_results.pack(state, state / "v4/lists/x", tmp_path / "out")
    assert about["count"] == dict(SUCCEEDED=2, FAILED=1) and not [n for n in listed if n.startswith("checkpoints") or "sealed" in n] and f"runs/{c.run_id}/scores/natural-path.json" in listed and "v4/report/v4.md" in listed
    assert pack_results.verify(goal, tmp_path / "back") == [] and (tmp_path / "back/v4/report/v4.md").read_text() == "a page\n" and json.loads((tmp_path / "back/manifest.json").read_text())["rows"][b.run_id]["status"] == "FAILED"
    more = pack_results.pack(state, state / "v4/lists/x", tmp_path / "more", seals=True, weights=("a43",))[2]
    assert f"runs/{c.run_id}/sealed/natural/seal.json" in more and "checkpoints/v4-joint/d1/content.pt" in more and "checkpoints/v4-joint/d2/content.pt" not in more
    raw = bytearray(goal.read_bytes())
    raw[len(raw) // 2] ^= 1
    goal.write_bytes(raw)
    assert "copy it again" in pack_results.verify(goal)[0]


def test_a_file_outside_the_target_folder_is_never_written(tmp_path):
    p = tmp_path / "x.tar.gz"
    with tarfile.open(p, "w:gz") as t:
        pack_results.add(t, "../out.txt", b"a")
        pack_results.add(t, "manifest.json", json.dumps(dict(files={"../out.txt": dict(sha256="ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb")})).encode())
    p.with_name(p.name + ".sha256").write_text(f"{pack_results.sha(p)}  {p.name}\n")
    assert any("not a plain file" in m for m in pack_results.verify(p, tmp_path / "in/side")) and not (tmp_path / "in/out.txt").exists() and not Path(tmp_path / "out.txt").exists()


def test_mps_has_to_be_five_percent_faster(tmp_path):
    say = lambda name, cost, workers, recompute=True: manifests.write_atomic(tmp_path / f"{name}.json", json.dumps(dict(workers=workers, recompute=recompute, card_seconds_per_arm={str(workers): cost})))
    with pytest.raises(Exception, match="run the pilot"):
        pilot.choose(tmp_path)
    say("pilot", 100, 8)
    assert pilot.choose(tmp_path) == "8 1 0"
    say("pilot-mps", 97, 10)
    assert pilot.choose(tmp_path) == "8 1 0"
    say("pilot-mps", 80, 10, False)
    assert pilot.choose(tmp_path) == "10 0 1"


def test_the_installer_is_read_by_bash_and_never_touches_the_shell_or_wp09():
    text = (check_jobs.ROOT / "scripts/research/a/ruche_install.sh").read_bytes()
    assert b"\r" not in text and not [w for w in (b"conda init", b"conda activate", b"envs/p14", b"sbatch ", b"rm -r", b"git reset", b"git clean") if w in text]
    assert not [m for m in check_jobs.file_problems(check_jobs.ROOT / "scripts/research/a/ruche_install.sh") if "installs" not in m]  # installing is its task, on the login node


def test_a_package_has_the_same_bytes_for_the_same_files_and_is_made_again_when_one_changes(tmp_path):
    (tmp_path / "a").write_text("one")
    (tmp_path / "b").write_text("two")
    files = {"x/a": tmp_path / "a", "x/b": tmp_path / "b"}
    package_ruche.pack(tmp_path / "1.tar", files), package_ruche.pack(tmp_path / "2.tar", dict(reversed(files.items())))
    first = package_ruche.digest(tmp_path / "1.tar")
    assert first == package_ruche.digest(tmp_path / "2.tar")
    with tarfile.open(tmp_path / "1.tar") as f:
        assert f.getnames() == ["x/a", "x/b"] and f.extractfile("x/b").read() == b"two"
    (tmp_path / "b").write_text("three")
    package_ruche.pack(tmp_path / "1.tar", files)
    assert package_ruche.digest(tmp_path / "1.tar") != first


class Mini:
    """A package of a few bytes with the shape of the real one, and a repository whose checks are stand-ins, to run the installer from end to end."""
    PARTS = ("forces_xyz_raw.mat", "tool", "chip", "work")

    def __init__(self, root):
        self.root, self.package, self.work = root, root / "package", root / "work"
        [p.mkdir() for p in (self.package, self.work)]
        hmm, repo = root / "hmm", root / "repo"
        self.git(root, "init", "-q", "-b", "main", hmm)
        self.commit(hmm, {"a.txt": "a"})
        self.git(root, "init", "-q", "-b", package_ruche.BRANCH, repo)
        self.git(repo, "-c", "protocol.file.allow=always", "submodule", "--quiet", "add", hmm.as_posix(), "external/HMM-model")
        self.commit(repo, {"jobs/research/a/v4/site.example.sh": "\n", "jobs/research/a/v4/env.sh": 'export HCDG_RAW="$WORKDIR/p14-a/data/raw"\npy() { case "$*" in *"$BROKEN"*) return 1;; esac; }\nfalse\n'})
        self.git(hmm, "bundle", "create", "-q", self.package / "hmm-model.bundle", "HEAD", "main")
        self.git(repo, "bundle", "create", "-q", self.package / "p14-a.bundle", package_ruche.BRANCH)
        (self.package / "install.sh").write_bytes((check_jobs.ROOT / "scripts/research/a/ruche_install.sh").read_bytes())
        self.archives(self.PARTS)

    @staticmethod
    def git(at, *args):
        subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@example.org", *map(str, args)], cwd=at, check=True, capture_output=True)

    def commit(self, repo, files):
        for name, text in files.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_bytes(text.encode())
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-q", "-m", "x")

    def archives(self, parts):
        for name, inside in (("nonastreda.tar", parts), ("weights.tar", ("w",))):
            with tarfile.open(self.package / name, "w") as t:
                for p in inside:
                    (self.root / "one").write_text(p)
                    t.add(self.root / "one", p)
        self.sums()

    def sums(self):
        names = [p for p in sorted(self.package.iterdir()) if p.name != "SHA256SUMS"]
        (self.package / "SHA256SUMS").write_bytes("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in names).encode())

    def install(self, broken="-nothing-"):
        env = dict(os.environ, WORKDIR=self.work.as_posix(), HOME=self.root.as_posix(), BROKEN=broken)
        env.pop("P14_SITE", None)
        r = subprocess.run([check_jobs.bash(), (self.package / "install.sh").as_posix(), "--no-environment"], env=env, capture_output=True, text=True, timeout=120, cwd=self.root)
        assert ("INSTALLED" in r.stdout) == (r.returncode == 0), r.stdout + r.stderr
        return r.returncode, r.stdout + r.stderr


def test_the_installer_says_installed_only_behind_every_check(tmp_path):
    if not check_jobs.bash():
        pytest.skip("no bash")
    m = Mini(tmp_path)
    code, said = m.install()
    assert code == 0, said
    assert m.install()[0] == 0  # a second time changes nothing
    for broken, says in (("encoders", "weights of an encoder"), ("check_jobs", "job file")):  # the first of them failed and the later one passed
        code, said = m.install(broken)
        assert code != 0 and says in said, said
    m.archives(("forces_xyz_raw.mat", "tool", "work"))
    (m.work / "p14-a/data/raw/chip").unlink()
    code, said = m.install()
    assert code != 0 and "raw/chip is missing" in said, said
    m.archives(m.PARTS)
    (m.package / "weights.tar").write_bytes((m.package / "weights.tar").read_bytes()[:-1] + b"x")
    code, said = m.install()
    assert code != 0 and "differs from the one that was packed" in said and "2/6" not in said, said
    (m.package / "weights.tar").write_bytes(b"no archive")
    m.sums()
    code, said = m.install()
    assert code != 0 and "not unpacked completely" in said, said
    m.archives(m.PARTS)
    (m.package / "p14-a.bundle").write_bytes(b"no bundle")
    m.sums()
    code, said = m.install()
    assert code != 0 and "bundle cannot be read" in said, said


CLUSTER = """P14_STATE=$PWD/../state LISTS=$PWD/../state/lists V4=v4.yaml V31=v31.yaml USER=${USER:-x}
queue=$P14_STATE/queue; mkdir -p "$P14_STATE"; touch "$queue"
bad_nodes() { echo ruche-gpu13,ruche-gpu16; }
py() { case "$*" in *check_jobs*--lists*) [ -d "$LISTS" ];; *--choose*) [ -f "$P14_STATE/chosen" ] && echo "4 0 0";; esac; }
squeue() { local n=""; while [ $# -gt 0 ]; do [ "$1" != -n ] || n=$2; [ "$1" != %j ] || { cut -d' ' -f2 "$queue"; return; }; shift; done; awk -v n="$n" '$2 == n {print $1}' "$queue"; }
sbatch() {
    local a after=- name script="" ids; ids=$(($(wc -l < "$queue") + 101))
    for a in "$@"; do case "$a" in --dependency=*) after=${a#*=};; *.sbatch) [ -n "$script" ] || script=$a;; esac; done
    for a in $(tr ',:' '  ' <<< "$after"); do case "$a" in after*|-) ;; *) grep -q "^$a " "$queue" || { echo "no job $a" >&2; return 1; };; esac; done
    name=$(sed -n 's/^#SBATCH --job-name=//p' "$script"); echo "$ids $name $after" >> "$queue"; echo "$ids;cluster"
}
"""


def test_every_phase_lines_up_its_jobs_behind_the_right_ones(tmp_path):
    if not check_jobs.bash():
        pytest.skip("no bash")
    here, repo, state = "jobs/research/a/v4", tmp_path / "repo", tmp_path / "state"
    (repo / here).mkdir(parents=True)
    for f in (check_jobs.ROOT / here).glob("*.s*"):
        (repo / here / f.name).write_bytes(CLUSTER.encode() if f.name == "env.sh" else f.read_bytes())
    Mini.git(repo, "init", "-q")
    Mini.git(repo, "add", "-A")
    Mini.git(repo, "commit", "-q", "-m", "x")

    def send(*args):
        old = (state / "queue").read_text().splitlines() if (state / "queue").exists() else []
        r = subprocess.run([check_jobs.bash(), f"{here}/submit.sh", *args], cwd=repo, capture_output=True, text=True, timeout=120)
        return r.returncode, [tuple(l.replace("p14-a-v4-", "").split()) for l in (state / "queue").read_text().splitlines()[len(old):]], r.stdout + r.stderr

    code, jobs, said = send("start")
    assert code == 0 and not jobs and "Nothing was submitted" in said and said.count("sbatch --parsable") == 10, said
    assert said.count("--exclude=ruche-gpu13,ruche-gpu16") == 4 and "--array=0-7" in said and said.count("--until") == 2, said  # check, caches, pilot and rows; all eight cards
    code, jobs, said = send("--submit", "continue")
    assert code != 0 and not jobs, said  # neither lists nor a chain that writes them
    code, jobs, said = send("--submit", "start")
    first = [("101", "check", "-"), ("102", "cache", "afterok:101"), ("103", "lists", "afterok:102"), ("104", "pilot", "afterok:103"), ("105", "cpu", "afterok:103"), ("106", "cpu", "afterany:105"),
             ("107", "gpu", "afterany:105,afterok:104"), ("108", "cpu", "afterany:107"), ("109", "score", "afterany:108"), ("110", "pack", "afterany:109")]
    assert code == 0 and jobs == first, said
    assert send("--submit", "start")[:2] == (2, [])  # never two chains
    code, jobs, said = send("--submit", "--rounds", "2", "continue")  # at once: the lists are still to be written, the pilot still to run
    rest = [("111", "cpu", "afterok:103"), ("112", "gpu", "afterany:111:107"), ("113", "cpu", "afterany:112"), ("114", "score", "afterany:113"),
            ("115", "gpu", "afterany:112"), ("116", "cpu", "afterany:115"), ("117", "score", "afterany:116"), ("118", "pack", "afterany:117")]
    assert code == 0 and jobs == rest, said

    (state / "lists").mkdir()
    (state / "chosen").touch()
    (state / "queue").write_text("")  # all of it is over
    assert send("--submit", "--partition", "gpua100", "more")[:2] == (2, [])  # one comparison, one kind of card
    for phase, names in (("continue", ["cpu", *["gpu", "cpu", "score"] * 3, "pack"]), ("more", ["cpu", "gpu", "cpu", "score", "pack"]), ("score", ["score", "pack"]),
                         ("extend", ["cpu", *["gpu", "cpu", "score"] * 2, "gpu", "cpu", "studies", "studies", "score", "pack"])):
        code, jobs, said = send("--submit", phase)
        assert code == 0 and [n for _, n, _ in jobs] == names, (phase, said)
    (state / "queue").write_text("")
    code, jobs, said = send("--submit", "wave1")
    assert code == 0 and [n for _, n, _ in jobs] == ["cpu", "cpu", "gpu", "cpu", "score", "pack"] and jobs[0][2] == "-", said


def test_a_bad_node_is_left_out_by_every_job_and_its_own_goes_to_another(tmp_path):
    """bad_nodes and bad_node of env.sh, with stand-ins for the commands of Slurm."""
    if not check_jobs.bash():
        pytest.skip("no bash")
    text = (check_jobs.ROOT / "jobs/research/a/v4/env.sh").read_text()
    of = lambda name: text[text.index(f"{name}() {{"):text.index("\n}\n", text.index(f"{name}() {{")) + 3]
    script = f"""set -euo pipefail
P14_STATE={tmp_path.as_posix()} SLURMD_NODENAME=ruche-gpu07 SLURM_JOB_ID=900 SLURM_JOB_NAME=p14-a-v4-gpu USER=x; mkdir -p "$P14_STATE"
squeue() {{ printf '%s\\n' '901_0 p14-a-v4-gpu gpu' '901_1 p14-a-v4-gpu gpu' '902 p14-a-v4-cpu cpu_med' '903 other gpu' '904 p14-a-v4-cache gpu'; }}
scontrol() {{ echo "scontrol $*" >> "$P14_STATE/said"; }}
sbatch() {{ echo "sbatch $*" >> "$P14_STATE/said"; }}
sleep() {{ :; }}
{of("bad_nodes")}{of("bad_node")}"""
    go = lambda tail: subprocess.run([check_jobs.bash(), "-c", script + tail], cwd=check_jobs.ROOT, capture_output=True, text=True, timeout=60)
    assert go("bad_nodes").stdout.strip() == "ruche-gpu13,ruche-gpu16,ruche-gpu17"
    assert go("P14_BAD_NODES=ruche-gpu03,ruche-gpu13; bad_nodes").stdout.strip() == "ruche-gpu03,ruche-gpu13,ruche-gpu16,ruche-gpu17"
    assert go("bad_node").returncode == 3
    every, said = "ruche-gpu07,ruche-gpu13,ruche-gpu16,ruche-gpu17", (tmp_path / "said").read_text().splitlines()
    assert go("bad_nodes").stdout.strip() == every
    assert said[:2] == [f"scontrol update JobId={k} ExcNodeList={every}" for k in (901, 904)]  # the waiting GPU jobs of this track and no others
    assert said[2].startswith("sbatch ") and f"scontrol update JobId=900 ExcNodeList={every} && scontrol release 900" in said[2] and said[3] == "scontrol requeuehold 900"
    (tmp_path / "said").unlink()
    assert go("SLURM_RESTART_COUNT=3; bad_node").returncode == 3 and "requeuehold" not in (tmp_path / "said").read_text()  # not for ever
