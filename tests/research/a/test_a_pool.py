"""Many processes on one state folder: claims, unfinished stages, the order of the work, and a pool that finishes a list."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from p14_common import manifests
from wp12_research import claims, pool

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/a/fixture.yaml"


def test_a_claim_keeps_others_out_and_that_of_a_dead_process_is_taken_over(tmp_path):
    a, b = claims.Claim(tmp_path / "x/lock"), claims.Claim(tmp_path / "x/lock")
    with a:
        with pytest.raises(claims.Busy, match="another job"):
            b.take()
        assert json.loads(b.holder())["pid"] == os.getpid()
    assert not a.path.exists()
    a.path.write_text("{}")
    old = time.time() - claims.STALE - 5
    os.utime(a.path, (old, old))
    with b:
        assert json.loads(b.holder())["pid"] == os.getpid()
    assert list((tmp_path / "x").iterdir()) == []


def test_an_unfinished_stage_is_kept_at_the_end_of_the_time_and_dropped_when_it_is_done(tmp_path, monkeypatch):
    p, made = claims.Part(tmp_path / "s/k.part"), []
    p.keep(lambda: made.append(1) or dict(epoch=1))
    assert not made and p.load() is None  # nothing is written before ten minutes have passed
    monkeypatch.setattr(claims, "_end", time.time() - 1)
    with pytest.raises(claims.Later):
        p.keep(lambda: dict(epoch=7))
    assert claims.Part(p.path).load() == dict(epoch=7)
    p.path.write_bytes(b"torn")
    assert p.load() is None
    p.drop()
    assert not p.path.exists()


def rows(*edges):
    return [SimpleNamespace(run_id=k, depends_on=tuple(d), stage="forecast", budget={}) for k, d in edges]


def test_the_row_with_the_longest_way_behind_it_goes_first_and_failures_stop_only_what_needs_them(tmp_path):
    r = rows(("short", ""), ("a", ""), ("b", "a"), ("c", "b"), ("d", "c"), ("bad", ""), ("after bad", ["bad"]), ("far behind bad", ["after bad"]))
    r[2].depends_on, r[3].depends_on, r[4].depends_on = ("a",), ("b",), ("c",)
    s = SimpleNamespace(rows=r, heavy=lambda v: True)
    b = pool.Board([s], "gpu", tmp_path)
    done = lambda k, how="SUCCEEDED", **m: (manifests.set_status(tmp_path / k, how, **m), b.cache.clear())
    assert b.next()[0][1].run_id == "a"
    (tmp_path / "a").mkdir(exist_ok=True)
    (tmp_path / "a/lock").touch()  # another worker has it
    assert b.next()[0][1].run_id == "bad"  # it has a row behind it, `short` has none
    done("bad", "FAILED", reason="on purpose")
    assert b.next()[0][1].run_id == "short"
    done("short")
    got, waiting = b.next()
    assert got is None and waiting == 4  # a, b, c, d; nothing can come of the row behind the failure
    (tmp_path / "a/lock").unlink()
    for k in "abcd":
        assert b.next()[0][1].run_id == k
        done(k)
    assert b.next() == (None, 0)
    assert pool.Board([SimpleNamespace(rows=r, heavy=lambda v: False)], "gpu", tmp_path).rows == []


def test_a_later_wave_starts_only_where_the_earlier_leaves_a_worker_idle(tmp_path):
    late, end = rows(("a", ""), ("b", "a"), ("c", "b")), rows(("last forecast", ""), ("after it", "last forecast"))
    late[1].depends_on, late[2].depends_on, end[1].depends_on = ("a",), ("b",), ("last forecast",)
    for r in late:
        r.budget = dict(wave=2)
    for r in end:
        r.budget = dict(wave=1)
    b = pool.Board([SimpleNamespace(rows=late + end, heavy=lambda v: True)], "gpu", tmp_path)
    assert b.next()[0][1].run_id == "last forecast"  # though `a` has the longer way behind it
    (tmp_path / "last forecast").mkdir()
    (tmp_path / "last forecast/lock").touch()
    assert b.next()[0][1].run_id == "a"


def test_only_rows_that_could_have_begun_are_read_from_the_disk(tmp_path, monkeypatch):
    chain = rows(*((f"{c}{i}", [f"{c}{i - 1}"] if i else ()) for c in "xy" for i in range(50)))
    b, read, first = pool.Board([SimpleNamespace(rows=chain, heavy=lambda v: True)], "gpu", tmp_path), [], manifests.get_status
    monkeypatch.setattr(manifests, "get_status", lambda p: read.append(Path(p).name) or first(p))
    assert b.next()[0][1].run_id == "x0" and set(read) == {"x0"}
    manifests.set_status(tmp_path / "x0", "SUCCEEDED")
    b.cache["x0"], read[:] = (time.time(), "SUCCEEDED"), []
    assert b.next()[0][1].run_id == "y0" and set(read) <= {"x1", "y0"} and len(read) == len(set(read))


def test_two_workers_finish_a_list_in_order_and_a_second_pool_finds_nothing_to_do(tmp_path):
    env = dict(os.environ, P14_STATE=str(tmp_path), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", PYTHONPATH=str(ROOT))
    call = lambda *a: subprocess.run([sys.executable, "-B", "-m", *map(str, a)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    out = call("wp12_research.run", "--config", CONFIG, "--stage", "prepare", "--dirty", "--out", tmp_path / "jobs")
    assert out.returncode == 0, out.stderr[-2000:]
    work = f"{CONFIG}={tmp_path / 'jobs/physics.jsonl'},{tmp_path / 'jobs/primary.jsonl'}"
    first = call("wp12_research.pool", "--work", work, "--kind", "cpu", "--workers", 2, "--stagger", 0, "--name", "first")
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]
    got = json.loads((tmp_path / "pools/first/summary.json").read_text())
    every = manifests.read_rows(tmp_path / "jobs/physics.jsonl") + manifests.read_rows(tmp_path / "jobs/primary.jsonl")
    assert got["rows"] == len(every) and not got["failed"] and all(manifests.get_status(tmp_path / "runs" / r.run_id)["status"] == "SUCCEEDED" for r in every)
    order = {d["row"]: n for n, d in enumerate(got["done"])}  # as they ended, whichever worker did them
    assert got["done"][0]["stage"] == "physics" and all(order[d] < order[r.run_id] for r in every for d in r.depends_on)
    again = call("wp12_research.pool", "--work", work, "--kind", "cpu", "--workers", 1, "--name", "again")
    assert again.returncode == 0 and json.loads((tmp_path / "pools/again/summary.json").read_text())["rows"] == 0


def test_a_row_without_room_begins_again_with_less_in_memory(monkeypatch):
    import torch
    monkeypatch.setenv("P14_RECOMPUTE", "0")
    seen, said = [], []

    def work(row, device, log):
        seen.append(os.environ["P14_RECOMPUTE"])
        if row == "large" and seen[-1] != "1" or row == "too large":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "SUCCEEDED"
    s = SimpleNamespace(execute=work)
    assert pool.execute(s, "small", "cuda", said.append) == "SUCCEEDED" and seen == ["0"] and not said
    assert pool.execute(s, "large", "cuda", said.append) == "SUCCEEDED" and seen == ["0", "0", "1"] and said
    with pytest.raises(torch.cuda.OutOfMemoryError):
        pool.execute(s, "too large", "cuda", said.append)
    assert os.environ["P14_RECOMPUTE"] == "0"  # the next row gets the fast way again


def test_a_pool_ends_with_the_rows_that_it_is_for(tmp_path, monkeypatch):
    """What only fills its places keeps its state and waits for the next pool."""
    env = dict(os.environ, P14_STATE=str(tmp_path), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", PYTHONPATH=str(ROOT))
    call = lambda *a: subprocess.run([sys.executable, "-B", "-m", *map(str, a)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    out = call("wp12_research.run", "--config", CONFIG, "--stage", "prepare", "--dirty", "--out", tmp_path / "jobs")
    assert out.returncode == 0, out.stderr[-2000:]
    first, every = tmp_path / "jobs/physics.jsonl", manifests.read_rows(tmp_path / "jobs/physics.jsonl")
    for r in every:  # all that the pool is for is done
        manifests.set_status(tmp_path / "runs" / r.run_id, "SUCCEEDED")
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    monkeypatch.setattr(pool, "LOOK", 0.0)
    (tmp_path / "pools/p").mkdir(parents=True)

    class Child:  # a worker in the middle of a long stage that fills a place
        code = None
        def __init__(self, *a, **k): pass
        def poll(self): return 0 if (tmp_path / "pools/p/over").exists() else None
        def terminate(self): raise AssertionError("nobody is killed")
    monkeypatch.setattr(pool.subprocess, "Popen", Child)
    monkeypatch.setattr(pool.signal, "signal", lambda *a: None)
    work = ["--work", f"{CONFIG}={tmp_path / 'jobs/primary.jsonl'}", "--until", f"{CONFIG}={first}", "--kind", "cpu", "--workers", "1", "--stagger", "0", "--name", "p"]
    assert pool.main(work) == 0 and (tmp_path / "pools/p/over").exists()
    monkeypatch.setattr(pool.claims, "_end", None)
    pool.obey(tmp_path / "pools/p/over")
    assert pool.claims.deadline() <= time.time()


def test_a_card_that_fails_in_every_place_is_a_fault_of_the_node(tmp_path, monkeypatch):
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    codes = dict(all=[pool.BROKEN] * 8, one=[pool.BROKEN] * 4 + [0])

    class Child:
        left = []
        def __init__(self, *a, **k): self.code = Child.left.pop(0)
        def poll(self): return self.code
        def terminate(self): pass
    monkeypatch.setattr(pool.subprocess, "Popen", Child)
    monkeypatch.setattr(pool.signal, "signal", lambda *a: None)
    monkeypatch.setattr(pool.time, "sleep", lambda s: None)
    monkeypatch.setattr(pool, "use_of_card", lambda: None)
    for name, code in (("all", pool.BROKEN), ("one", 1)):
        Child.left = [pool.BROKEN, *([0] if name == "one" else [pool.BROKEN]), *codes[name]]
        assert pool.main(["--work", "x=y", "--kind", "gpu", "--workers", "2", "--stagger", "0", "--name", name]) == code, name
