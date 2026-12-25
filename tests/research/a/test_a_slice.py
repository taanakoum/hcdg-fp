"""The first vertical slice: one legal asynchronous record, a lost force recording, a late inspection, a replay, a forecast, a seal and a scorer
that has never seen the model. Synthetic tools with a known truth; nothing here says anything about real tools."""

import math

import numpy as np
import pytest
import torch

from p14_common import api
from p14_common.artifacts import open_seal, score
from p14_common.contracts import Availability, HiddenAccess, digest
from p14_common.labels import LabelRegistry, OutcomeStore, training_targets
from p14_common.manifests import RunRow
from p14_common.metrics import paired
from p14_common.replay import Intervention, ForecastLog, queries, visible_prefix
from p14_common.splits import FitScope
from p14_common.synthetic import REGISTRY, cohort
from p14_common.testing import _band, _speed, event_protocol, path_protocol
from wp12_research.conditional_innovations import ObservationModel
from wp12_research.evaluate import Forecaster, Parts
from wp12_research.observations import SOURCES, Calibrator, ChangeBaseline, Scaler, compile_events
from wp12_research.process import ProcessSpec, WearProcess
from wp12_research.smc import Settings

SOURCE = SOURCES["synthetic"]


class Instruments:
    """Reads the wear off the photo and the speed off the 60 Hz line, as a real gauge would. No fit, no label."""

    def __init__(self, baseline, use_speed=True):
        self.baseline, self.use_speed = baseline, use_speed

    def __call__(self, events, tokens):
        raw = np.full((len(events.ids), 4), np.nan)
        for i, e in enumerate(events.ids):
            name = SOURCE.names[events.src[i]]
            if name == "tool_photo":
                raw[i, 0] = _band(tokens[e])
            elif name == "force" and self.use_speed:
                raw[i, 1:] = _speed(tokens[e]) * np.array([0.2, 0.4, 0.8]) - self.baseline(30.0, 0.0)
        return raw, np.zeros((len(events.ids), 2))


def parts(c, held, use_speed=True, seed=17, particles=256):
    fit = tuple(a for a in c.assets if a != held)
    scope, slopes = FitScope("development", fit, (held,)), []
    for a in fit:  # the population of speeds comes from the training tools
        q = queries(c.records, a)
        y = training_targets(scope, [v.query_id for v in q], LabelRegistry(c.load)).value
        slopes.append(math.log(np.polyfit([v.exposure / 1000 for v in q], y, 1)[0]))
    baseline = ChangeBaseline(np.array([[0.2, 0, 0], [0.4, 0, 0], [0.8, 0, 0]]) * math.exp(np.mean(slopes)))
    process = WearProcess(ProcessSpec("ou", kappa=0.1), mu=np.mean(slopes), sigma_u=max(np.std(slopes, ddof=1), 0.02), w0_mean=15.0, w0_sd=5.0,
                          sigma_v=0.05).requires_grad_(False)
    torch.manual_seed(0)
    o = ObservationModel(SOURCE.names, SOURCE.families, rank=0, scale=(20.0, 10.0, 15.0, 25.0)).requires_grad_(False)
    o.w3.zero_(), o.load.mul_(0.2), o.factor.mul_(0)
    o.raw_diag.copy_(torch.tensor([[-0.5, -1.0, -1.0, -1.0]] * 4))
    o.raw_diag[2, 0] = -2.2
    cal = Calibrator({n: dict(intercept=0.0, slope=1.0, changes=[1.0] * 3, sd=[3.0] * 4) for n in SOURCE.names})
    p = Parts(scope, "synthetic", process, o, Instruments(baseline, use_speed), baseline, cal, Scaler(), grade_sigma=2.0, grade_nu=math.inf,
              settings=Settings(particles, 9), seed=seed, config_digest=digest("slice"), name=f"speed={use_speed}")
    p.digest = digest([p.scope.digest, p.name, seed])
    return p


@pytest.fixture(scope="module")
def c():
    return cohort("positive")


@pytest.fixture(scope="module")
def scenario(c):
    """Force of pass 5 never recorded; the photo of pass 9, normally there for the forecast of pass 10, delivered for that of pass 13."""
    a = c.assets[1]
    force, photo = f"{a.key}/P5/force", f"{a.key}/P9/photo"
    return a, Intervention("force gap, photo late", never=frozenset([force]), late=((photo, 3),)), force, photo


def run(f, c, a, how=None):
    return [api.predict(visible_prefix(c.records, c.links, q, how, REGISTRY), f, how.name if how else "natural", None) for q in queries(c.records, a)]


def test_the_record_is_read_as_registered(c, scenario):
    a, how, force, photo = scenario
    q = queries(c.records, a)
    before, after = (compile_events(visible_prefix(c.records, c.links, q[k], how, REGISTRY), SOURCE) for k in (11, 12))
    assert force not in before.ids and force not in after.ids and photo not in before.ids and photo in after.ids
    i = after.ids.index(photo)
    assert after.at[i] == 9 and SOURCE.names[after.src[i]] == "tool_photo"  # dated where it was taken
    gap = next(r.acquisition.origin.end for r in c.records if r.event_id == force)
    at = next(k for k, v in enumerate(q) if v.exposure == gap)
    prefix = visible_prefix(c.records, c.links, q[at], how, REGISTRY)
    assert dict(prefix.lineage.sources)["force"] == Availability.NEVER_ACQUIRED
    e = compile_events(prefix, SOURCE)
    assert not any("force" in SOURCE.names[e.src[k]] and e.s[e.at[k]] * 1000 == gap for k in range(len(e.ids)))


def test_replay_equals_a_fresh_run_and_leaves_issued_forecasts_alone(c, scenario):
    a, how, *_ = scenario
    p, log = parts(c, a), ForecastLog()
    follow, again = Forecaster(p, c.payloads, draws=200), Forecaster(p, c.payloads, draws=200, fresh=True)
    counts = []
    for x, y in zip(run(follow, c, a, how), run(again, c, a, how)):
        log.issue(x)
        counts.append((x.numerics["recomputed"], y.numerics["recomputed"]))
        assert x.point == y.point and np.array_equal(x.arrays["survival"], y.arrays["survival"]) and np.array_equal(x.arrays["change"], y.arrays["change"])
    n = len(counts)
    assert counts[11][0] == 2 and counts[12][0] == 5 and counts[-1] == (2, n + 1)  # the late photo costs three positions more, once
    with pytest.raises(Exception, match="issued already"):
        log.issue(x)


def test_when_the_photo_has_arrived_the_forecast_is_that_of_a_punctual_photo(c, scenario):
    a, how, *_ = scenario
    punctual = Intervention(how.name, never=how.never)
    f = Forecaster(parts(c, a), c.payloads, draws=200)
    late, on_time = run(f, c, a, how), run(Forecaster(parts(c, a), c.payloads, draws=200), c, a, punctual)
    assert late[11].point != on_time[11].point
    assert [x.point for x in late[12:]] == [x.point for x in on_time[12:]]


def test_nothing_after_the_cutoff_changes_a_forecast(c, scenario):
    a, how, *_ = scenario
    q = queries(c.records, a)[6]
    f = lambda records, payloads: api.predict(visible_prefix(records, c.links, q, None, REGISTRY), Forecaster(parts(c, a), payloads, draws=100), "natural", None)
    later = {r.event_id for r in c.records if r.release.order > q.order}
    broken = {k: (np.full_like(np.asarray(v, float), 9e9) if not isinstance(v, str) else "broken") if k in later else v for k, v in c.payloads.items()}
    cut = [r for r in c.records if r.event_id not in later]
    assert f(c.records, c.payloads).point == f(c.records, broken).point == f(cut, c.payloads).point
    prefix = visible_prefix(c.records, c.links, q, None, REGISTRY)
    with pytest.raises(HiddenAccess):
        prefix.payload(c.payloads, next(iter(later & set(c.payloads))))


def test_a_text_made_from_the_force_counts_only_when_the_force_is_lost(c, scenario):
    a, *_ = scenario
    q = queries(c.records, a)[3]
    force = frozenset(r.event_id for r in c.records if r.acquisition.modality == "force")
    names = lambda how: {SOURCE.names[k] for k in compile_events(visible_prefix(c.records, c.links, q, how, REGISTRY), SOURCE).src}
    assert names(None) == {"force", "tool_photo"} and "text_force" in names(Intervention("lost", lost=force)) and names(Intervention("never", never=force)) == {"tool_photo"}


def test_sealed_forecasts_are_scored_by_code_that_never_saw_the_model(tmp_path):
    """With a hidden speed the speed reading helps; in the cohort without one it does not."""
    gain = {}
    for effect in ("positive", "null"):
        c, energy = cohort(effect), {}
        for use in (False, True):
            out = []
            for a in c.assets:
                out += run(Forecaster(parts(c, a, use), c.payloads, draws=200), c, a)
            assert not any(p.failed for p in out) and all(p.numerics["min_ess"] > 0 for p in out)
            path = api.seal(out, RunRow("a", "fixture", digest("slice"), {}, 17, candidate=f"speed={use}"), tmp_path / f"{effect}-{use}")
            assert len(open_seal(path).predictions) == len(out)
            store = OutcomeStore(c.load, c.assets)
            energy[use] = score(path, store, path_protocol())["summary"]["energy"]["per_asset"]
            event = score(path, store, event_protocol())["summary"]
            assert np.isfinite(event["log_score"]["mean"]) and event["brier_300"]["mean"] < 0.25
        gain[effect] = paired(energy[False], energy[True])
    assert gain["positive"].improvement > 0.05 and gain["positive"].interval[0] > 0
    assert gain["null"].improvement < 0.03


def test_a_recording_that_starts_inside_a_gap_gets_its_own_position(c):
    """Two real force recordings begin after an unrecorded stretch and not at a pass end. The start must be on the timeline."""
    import dataclasses

    from p14_common.contracts import Interval
    a = c.assets[2]
    q = queries(c.records, a)
    e = f"{a.key}/P8/force"
    old = next(r for r in c.records if r.event_id == e).acquisition.origin
    start = old.start + 30.0
    moved = tuple(r if r.event_id != e else dataclasses.replace(r, acquisition=dataclasses.replace(r.acquisition, origin=Interval(start, old.end, old.unit))) for r in c.records)
    plain, ev = (compile_events(visible_prefix(rec, c.links, q[-1], None, REGISTRY), SOURCE) for rec in (c.records, moved))
    i = ev.ids.index(e)
    assert len(ev.s) == len(plain.s) + 1 and abs(1000 * ev.s[ev.begin[i]] - start) < 1e-9 and abs(1000 * ev.s[ev.at[i]] - old.end) < 1e-9
    assert np.allclose(1000 * ev.s[ev.passes], [v.exposure for v in q]) and ev.end_release[ev.begin[i]] == -1
    assert len(plain.passes) == len(q) and (np.diff(plain.passes) == 1).all()
    before = compile_events(visible_prefix(moved, c.links, q[5], None, REGISTRY), SOURCE)
    assert len(before.s) == 7  # nobody knows yet that a recording will start there
