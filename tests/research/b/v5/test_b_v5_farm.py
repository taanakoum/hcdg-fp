"""The scheduler with a pretended clock and pretended fits, and once with real processes. No network is trained here."""

import dataclasses
import os
import time
from collections import Counter

import pytest

from wp13_evidence import common
from wp13_evidence.v5 import farm

HOUR = 3600.0


@dataclasses.dataclass(frozen=True)
class Row:
    run_id: str
    stage: str = "task"
    depends_on: tuple = ()
    candidate: str = ""

    @property
    def output(self):
        return f"x/{self.stage}/{self.run_id}"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Fake:
    """A fit that ends after some seconds with what the script says"""

    def __init__(self, clock, seconds, ends):
        self.clock, self.until, self.ends, self.stopped = clock, clock() + seconds, ends, False

    def alive(self):
        return self.clock() < self.until and not self.stopped

    def stop(self):
        self.stopped = True

    def outcome(self):
        return self.ends


def book(rows, **size):
    return {r.run_id: dict(wave=0, tier=1, size=size.get(r.run_id, "base")) for r in rows}


def world(tmp_path, rows, clock, seconds=100, script=None, names=("a",), about=None, estimate=None, **more):
    """Supervisors that share a folder. script {run: [ends, ...]}"""
    script, started = {k: list(v) for k, v in (script or {}).items()}, []

    def make(name):
        board = farm.Board(tmp_path, name)

        def start(row, gigabytes):
            ends = script[row.run_id].pop(0) if script.get(row.run_id) else ("finished", None)
            h = Fake(clock, seconds if not isinstance(seconds, dict) else seconds[row.run_id], ends)
            started.append((clock(), name, row.run_id))

            def leave():
                h.until, h.ends = clock() + 30, ("left", None)
            return h, leave
        return farm.Supervisor(rows, about or book(rows), board, start, clock=clock, sleep=clock.sleep, seconds=estimate, log=lambda *_: None, **more)
    return [make(n) for n in names], started


def test_everything_runs_once_and_after_what_it_needs(tmp_path):
    rows = [Row("a"), Row("b"), Row("c", depends_on=("a",)), Row("d", depends_on=("c", "b")), Row("s", "seal", ("d",))]
    clock = Clock()
    (s,), started = world(tmp_path, rows, clock, workers=2)
    assert s.run() == dict(finished=4)
    order = [r for *_, r in started]
    assert sorted(order) == ["a", "b", "c", "d"] and order.index("c") > order.index("a") and order.index("d") == 3  # the seal belongs to another process
    assert s.board.done() == {"a", "b", "c", "d"} and not s.board.claimed()
    assert clock() - 1000 < 400  # two at a time: three rounds, not four


def test_the_longest_chain_goes_first_and_waves_come_before_it(tmp_path):
    rows = [Row("short"), Row("p"), Row("q", depends_on=("p",)), Row("r", depends_on=("q",)), Row("late")]
    about = book(rows) | dict(late=dict(wave=1, tier=1, size="base"))
    (s,), started = world(tmp_path, rows, Clock(), workers=1, about=about)
    s.run()
    assert [r for *_, r in started] == ["p", "q", "r", "short", "late"] or [r for *_, r in started][0] == "p" and started[-1][2] == "late"


def test_memory_is_never_promised_twice(tmp_path):
    rows = [Row(f"l{i}") for i in range(3)] + [Row(f"s{i}") for i in range(6)]
    clock = Clock()
    (s,), _ = world(tmp_path, rows, clock, workers=8, memory=24.0, about=book(rows, l0="large", l1="large", l2="large", **{f"s{i}": "small" for i in range(6)}))
    most, fill = [0.0], s.fill

    def watched():
        out = fill()
        most[0] = max(most[0], sum(h["gb"] for h in s.running.values()))
        return out
    s.fill = watched
    assert s.run() == dict(finished=9) and 20 < most[0] <= 24


def test_a_large_fit_is_not_starved_by_small_ones(tmp_path):
    rows = [Row("a"), Row("big")] + [Row(f"s{i:02d}") for i in range(60)]
    about = {r.run_id: dict(wave=0, tier=1 if r.run_id in ("a", "big") else 2, size="large" if r.run_id == "big" else "small") for r in rows}
    clock = Clock()
    seconds = {r.run_id: 170 + 13 * (i % 7) for i, r in enumerate(rows)}
    (s,), started = world(tmp_path, rows, clock, seconds=seconds, workers=8, memory=12.0, about=about, reserve=dict(large=12.0), patience=600)
    s.run()
    assert next(t for t, _, r in started if r == "big") - 1000 < 1000


def test_lack_of_memory_doubles_the_promise_and_a_wrong_fit_stops_only_its_own_chain(tmp_path):
    rows = [Row("m"), Row("bad"), Row("after", depends_on=("bad",)), Row("fine"), Row("node")]
    script = dict(m=[("oom", "CUDA out of memory")] * 2, bad=[("code", "ValueError: no")] * 5, node=[("killed", "")] * 9)
    (s,), started = world(tmp_path, rows, Clock(), workers=2, memory=40, script=script)
    asked, claim = [], s.board.claim
    s.board.claim = lambda run, **k: (asked.append((run, k["gb"])), claim(run, **k))[1]
    s.run()
    assert [g for r, g in asked if r == "m"] == [5, 10, 20]
    count = Counter(r for *_, r in started)
    assert count == dict(m=3, bad=1, fine=1, node=3) and s.board.done() == {"m", "fine"}
    table, reasons, unsupported = farm.status(rows, book(rows), s.board, tmp_path)
    assert table[0, "task"] == dict(done=2, failed=2, blocked=1) and set(reasons) == {"bad", "node"} and reasons["bad"] == "ValueError: no" and not unsupported
    assert s.board.forgive(["bad"]) == 1
    (t,), again = world(tmp_path, rows, Clock(), workers=2)
    t.run()
    assert [r for *_, r in again] == ["bad", "after"]  # `node` is still hopeless, `bad` was forgiven


def test_two_nodes_share_a_list_and_a_dead_one_is_replaced(tmp_path):
    rows = [Row(f"r{i:02d}") for i in range(12)]
    clock = Clock()
    (a, b), started = world(tmp_path, rows, clock, names=("a", "b"), workers=2)
    a.look(), b.look()
    for _ in range(400):
        for s in (a, b):
            s.reap(), s.look(), s.fill()
        clock.sleep(5)
    assert Counter(r for *_, r in started) == Counter(r.run_id for r in rows) and {n for _, n, _ in started} == {"a", "b"}

    dead, alive = farm.Board(tmp_path / "2", "dead", stale=600), farm.Board(tmp_path / "2", "alive", stale=600)
    assert dead.claim("x") and not alive.claim("x")
    old = time.time() - 900
    for p in (dead.folder / "claims" / "x", dead.folder / "claims" / "x" / "beat"):
        os.utime(p, (old, old))
    assert dead.owner("x") == "dead" and alive.claim("x") and alive.owner("x") == "alive"
    assert not dead.beat("x") and alive.beat("x")  # the first one learns that it has lost the fit
    dead.release("x")
    assert alive.claimed() == {"x"}  # and cannot give away what is not its own
    alive.finish("x"), alive.release("x")
    assert not dead.claim("x") and not dead.claimed()  # finished while the list was being read


def test_the_end_of_a_job_leaves_fits_that_can_go_on(tmp_path):
    rows = [Row("fit"), Row("forecast", "predict"), Row("short", "predict")]
    clock = Clock()
    seconds = dict(fit=10 * HOUR, forecast=3 * HOUR, short=600)
    (s,), started = world(tmp_path, rows, clock, seconds=seconds, workers=3, deadline=1000 + 2 * HOUR, estimate=lambda r: seconds[r.run_id])
    assert s.run() == dict(finished=1, left=1)
    assert {r for *_, r in started} == {"fit", "short"}  # a forecast that cannot end in time is not begun
    assert clock() < 1000 + 2 * HOUR and not s.board.claimed() and s.board.done() == {"short"}


def test_an_idle_gpu_is_given_back(tmp_path):
    rows = [Row("a"), Row("b", depends_on=("a",))]
    clock = Clock()
    (s, other), _ = world(tmp_path, rows, clock, names=("s", "other"), idle=900)
    assert other.board.claim("a")
    s.board.stale = 1e9
    s.run()
    assert 900 <= clock() - 1000 < 1000


def fit(index, leave, gigabytes):
    """Body of a real process"""
    if index == 0:
        print("a fit")
        return "SUCCEEDED"
    if index == 1:
        raise RuntimeError("CUDA out of memory. Tried to allocate")
    if index == 2:
        os._exit(-9 if os.name != "nt" else 137)
    while not leave():
        time.sleep(0.02)
    return "RUNNING"


def test_real_processes_say_how_they_ended(tmp_path):
    rows = [Row(n) for n in ("ok", "oom", "gone", "long")]
    board = farm.Board(tmp_path)
    start = farm.starter(fit, rows, board, "fork" if os.name != "nt" else "spawn")
    found = {}
    for r in rows:
        p, leave = start(r)
        if r.run_id == "long":
            leave()
        found[r.run_id] = p.outcome()
    assert found["ok"] == ("finished", None) and found["oom"][0] == "oom" and found["gone"][0] == "killed" and found["long"] == ("left", None)
    assert "a fit" in (board.folder / "logs" / "ok.log").read_text(encoding="utf-8")


def test_a_finished_fit_is_known_from_its_status_file(tmp_path):
    rows = [Row("a"), Row("b", depends_on=("a",))]
    common.status(tmp_path / rows[0].output, "SUCCEEDED", run_id="a")
    board = farm.Board(tmp_path / "farm")
    assert board.reconcile(rows, tmp_path) == 1 and board.done() == {"a"}


@pytest.mark.parametrize("text,kind", [("torch.OutOfMemoryError: CUDA out of memory", "oom"), ("RuntimeError: CUDA error: an illegal memory access", "device"), ("ValueError: nan", "code"), ("", "code")])
def test_kinds_of_failure(text, kind):
    assert farm.kind_of(text) == kind


# a GPU that breaks, and a GPU that is full

class Card:
    """A pretended node: from some moment on everything that runs on its GPU dies, as on ruche-gpu16 on 8 December 2026"""

    def __init__(self, clock, breaks=None):
        self.clock, self.breaks = clock, breaks

    def broken(self):
        return self.breaks is not None and self.clock() >= self.breaks


def node(tmp_path, name, rows, clock, card, started, bad=None, seconds=100, **more):
    board = farm.Board(tmp_path, f"{name}.cluster-77", bad=bad)

    def start(row, gigabytes):
        started.append((name, row.run_id))

        class Fit(Fake):
            def alive(self):
                return super().alive() and not card.broken()

            def outcome(self):
                return ("device", "RuntimeError: CUDA error: unspecified launch failure") if card.broken() else self.ends
        h = Fit(clock, seconds, ("finished", None))

        def leave():
            h.until, h.ends = min(h.until, clock() + 30), ("left", None) if h.until > clock() + 30 else h.ends
        return h, leave
    return farm.Supervisor(rows, book(rows), board, start, clock=clock, sleep=clock.sleep, log=lambda *_: None, **more)


def test_a_gpu_that_breaks_under_its_fits_is_left_and_spoils_nothing(tmp_path):
    """The GPU test at the start had passed on ruche-gpu16, and twenty minutes later all 16 fits died at once. A farm that goes on there would take every fit of the list and fail it three times"""
    rows, clock, started, bad = [Row(f"r{i:02d}") for i in range(40)], Clock(), [], tmp_path / "bad"
    sick = node(tmp_path / "farm", "ruche-gpu16", rows, clock, Card(clock, 1250), started, bad, workers=8)
    result = sick.run()
    assert sick.sick and result == dict(finished=16, device=8) and len(started) == 24, "no fit was begun after the GPU had broken"
    assert not sick.board.claimed()
    again = node(tmp_path / "farm", "ruche-gpu16", rows, clock, Card(clock, 0), started, bad, workers=8)
    again.run()
    assert again.sick and len(started) == 32  # the second chance that the job gives after its longer test costs one more attempt, and there is no third
    # the job writes the name of the node down: nothing that the device did there counts for a fit
    assert {k["device"] for k in sick.board.failures().values()} == {1, 2} or {k["device"] for k in sick.board.failures().values()} == {2}
    bad.mkdir()
    (bad / "ruche-gpu16").write_text("failed twice", encoding="utf-8")
    assert all(not v for v in sick.board.failures().values())
    sound = node(tmp_path / "farm", "ruche-gpu17", rows, clock, Card(clock), started, bad, workers=8)
    assert sound.run() == dict(finished=24) and sound.board.done() == {r.run_id for r in rows}


def test_one_failure_of_the_device_asks_the_gpu_and_goes_on_if_it_answers(tmp_path):
    rows, asked = [Row("a"), Row("b"), Row("c")], []
    for answer, sick in ((True, False), (False, True)):
        clock = Clock()
        (s,), started = world(tmp_path / str(answer), rows, clock, workers=1, script=dict(a=[("device", "cuDNN error")]), sound=lambda: asked.append(1) or answer)
        s.run()
        assert s.sick == sick and len(asked) == 1 and (s.board.done() == {"a", "b", "c"}) == answer
        asked.clear()


def test_a_gpu_on_which_nothing_moves_is_asked(tmp_path):
    """A card that fell off the bus ends nothing: its fits hang, and a farm would wait for them until its time is over"""
    for answer in (True, False):
        clock, asked = Clock(), []
        (s,), _ = world(tmp_path / str(answer), [Row("hangs")], clock, seconds=3 * HOUR, usage=lambda running: 0, sound=lambda: asked.append(clock()) or answer)
        s.run()
        assert s.sick != answer and asked[0] - 1000 == pytest.approx(1800, abs=130) and len(asked) == (5 if answer else 1)
    clock, asked = Clock(), []
    (s,), _ = world(tmp_path / "busy", [Row("works")], clock, seconds=3 * HOUR, usage=lambda running: 80, sound=lambda: asked.append(1))
    assert s.run() == dict(finished=1) and not asked


def test_an_index_out_of_range_is_an_error_of_the_code_on_every_node():
    assert farm.kind_of("RuntimeError: CUDA error: device-side assert triggered") == "code"
    assert farm.kind_of("RuntimeError: CUDA error: unspecified launch failure") == farm.kind_of("RuntimeError: CUDA error: MPS client failed to connect to the MPS control daemon") == "device"


def loads(**by):
    return lambda r: by.get(r.stage)


def test_a_gpu_is_filled_by_what_its_fits_were_seen_to_take(tmp_path):
    """Forecasts take an eighth of the card, joint fits a third. By the guess for their size only six of either would run"""
    rows = [Row(f"p{i:02d}", "predict") for i in range(24)] + [Row(f"j{i}", "joint") for i in range(6)]
    load = loads(predict=farm.Load("predict", 2.0, 1 / 8, 2.0), joint=farm.Load("joint", 9.0, 1 / 3, 1.5))
    clock = Clock()
    (s,), started = world(tmp_path, rows, clock, workers=8, memory=38.0, load=load)
    most, fill = Counter(), s.fill

    def watched():
        out, kinds = fill(), Counter(h["row"].stage for h in s.running.values())
        most["predict"], most["joint"] = max(most["predict"], kinds["predict"]), max(most["joint"], kinds["joint"])
        assert kinds["predict"] / 8 + kinds["joint"] / 3 <= 1 + 1e-6 and sum(h["gb"] for h in s.running.values()) <= 38
        return out
    s.fill = watched
    assert s.run() == dict(finished=30) and most == dict(predict=8, joint=3)
    assert clock() - 1000 < 560  # three rounds of forecasts and two of joint fits


def test_memory_that_was_too_little_for_one_fit_is_not_tried_with_its_kind_again(tmp_path):
    rows = [Row(f"j{i}", "joint") for i in range(4)] + [Row("t", "task")]
    (s,), _ = world(tmp_path, rows, Clock(), workers=1, load=loads(joint=farm.Load("joint", 4.0, 1.0), task=farm.Load("task", 3.0, 1.0)), script=dict(j0=[("oom", "CUDA out of memory")]))
    asked, claim = [], s.board.claim
    s.board.claim = lambda run, **k: (asked.append((run, k["gb"])), claim(run, **k))[1]
    assert s.run() == dict(oom=1, finished=5)
    assert dict(asked) == dict(j0=8.0, j1=8.0, j2=8.0, j3=8.0, t=3.0) and asked[0] == ("j0", 4.0)


def test_a_forecast_among_others_takes_longer_and_is_not_begun_too_late(tmp_path):
    clock = Clock()
    (s,), started = world(tmp_path, [Row("p", "predict")], clock, seconds=3000, deadline=1000 + 2 * HOUR, estimate=lambda r: 3000.0, load=loads(predict=farm.Load("p", 2.0, 0.25, 2.5)))
    s.run()
    assert not started  # alone it would end in time, among four it needs 7,500 s


def test_the_next_campaign_gets_what_the_first_one_leaves_free(tmp_path):
    """Two lists with folders of their own. The long chain of the first one leaves three of four places free for hours"""
    one, two = [Row("a"), Row("b", depends_on=("a",)), Row("c", depends_on=("b",))], [Row(f"x{i}") for i in range(9)]
    clock = Clock()
    boards = [farm.Board(tmp_path / n, "s") for n in ("one", "two")]
    started = []

    def start(row, gigabytes):
        started.append(row.run_id)
        return Fake(clock, 100, ("finished", None)), lambda: None
    about = book(one + two)
    about |= {r.run_id: dict(about[r.run_id], list=1, wave=0) for r in two} | {r.run_id: dict(about[r.run_id], list=0, wave=3) for r in one}
    s = farm.Supervisor(one + two, about, farm.Boards([(one, boards[0]), (two, boards[1])]), start, workers=4, clock=clock, sleep=clock.sleep, log=lambda *_: None)
    assert s.run() == dict(finished=12) and started[0] == "a" and clock() - 1000 < 360
    assert boards[0].done() == {"a", "b", "c"} and boards[1].done() == {r.run_id for r in two} and not boards[0].claimed() | boards[1].claimed()
    with pytest.raises(ValueError, match="the same fit"):
        farm.Boards([(one, boards[0]), (one, boards[1])])
