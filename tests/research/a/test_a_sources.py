"""A stored stage belongs to the code that made it."""

import pytest
from wp12_research import sources, train


@pytest.fixture
def copied(tmp_path, monkeypatch):
    """The source files in a folder of their own, where a test may change them."""
    for f in sources.BELOW + ("wp12_research/v4",):
        (tmp_path / f).mkdir(parents=True, exist_ok=True)
        for p in (sources.ROOT / f).glob("*.py"):
            (tmp_path / f / p.name).write_bytes(p.read_bytes())
    monkeypatch.setattr(sources, "ROOT", tmp_path)
    sources.digest_of.cache_clear()
    yield tmp_path
    sources.digest_of.cache_clear()


def change(path):
    path.write_bytes(path.read_bytes() + b"\n# another line\n")
    sources.digest_of.cache_clear()


def test_changed_code_never_reuses_a_stored_stage(copied, tmp_path):
    made, s = [], train.Stages(tmp_path / "stages", "x")
    get = lambda name="v4-joint": s.get(name, "k" * 64, dict(scope="s", config_digest="c"), lambda: made.append(name) or len(made))[0]
    assert get() == 1 and get() == 1  # the same code finds the stage
    change(copied / "wp12_research/v4/training.py")
    assert get() == 2 and get() == 2
    change(copied / "wp12_research/v4/scoring.py" if (copied / "wp12_research/v4/scoring.py").exists() else copied / "wp12_research/v4/jobs.py")
    assert get() == 2  # what only schedules or scores takes no part in a fit
    change(copied / "wp12_research/readers.py")
    assert get() == 3


def test_v4_leaves_the_stages_of_v31_alone_and_line_ends_do_not_count(copied):
    old, new = sources.digest_of("3.1"), sources.digest_of("4")
    change(copied / "wp12_research/v4/training.py")
    assert sources.digest_of("3.1") == old and sources.digest_of("4") != new
    p = copied / "wp12_research/process.py"
    p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    sources.digest_of.cache_clear()
    assert sources.digest_of("3.1") == old


def test_every_passive_name_is_a_file_or_a_planned_one():
    planned = {"cli", "pilot", "report", "scoring"}
    for folder, names in sources.PASSIVE.items():
        for n in names:
            assert (sources.ROOT / folder / f"{n}.py").exists() or n in planned, f"{folder}/{n}"
