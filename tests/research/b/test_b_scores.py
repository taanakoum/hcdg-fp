"""Numbers: likelihoods, survival arithmetic, divergences and the reference checks of the task file."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import integrate
from scipy.special import expit, logsumexp
from scipy.stats import t as student

from wp13_evidence import common, heads, registry, report, scores, targets, views

D = torch.float64


def law(k=12, width=60.0, crossed=None, tail=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    return scores.SurvivalLaw(torch.randn(k, generator=g, dtype=D) - 1.5, width, crossed, tail)


def test_reference_checks_of_the_task_file():
    S = .9 * np.cumprod(np.r_[1., np.repeat(.8, 10)])
    assert .1 + sum(-np.diff(S)) + S[-1] == pytest.approx(1)
    assert np.exp(np.log(S[2]) + np.log(-np.expm1(np.log(S[5]) - np.log(S[2])))) == pytest.approx(S[2] - S[5])
    # the same numbers from our own law
    z = torch.full((10,), float(np.log(.2 / .8)), dtype=D)
    ours = scores.SurvivalLaw(z, 60.0, torch.tensor(float(np.log(.1 / .9)), dtype=D))
    assert np.exp(ours.log_edges().numpy()) == pytest.approx(S)
    assert float(torch.exp(-ours.nll("interval", torch.tensor(120.0), torch.tensor(300.0)))) == pytest.approx(S[2] - S[5])
    assert (views.MASKS, len(views.EDGES), len(views.FACES)) == (8, 12, 6)
    assert 3 * 256 + 16 + 2 == 786
    q = np.r_[1., expit(-np.array([-1., 0., 1.])), 0.]
    assert np.allclose(-np.diff(q), torch.exp(scores.ordinal_log_probs(torch.tensor(0.0, dtype=D), torch.tensor([-1., 0., 1.], dtype=D))).numpy())


@pytest.mark.parametrize("crossed,tail", [(None, None), (-2.0, None), (0.3, -1.0)])
def test_a_survival_law_is_one_distribution(crossed, tail):
    as_tensor = lambda v: None if v is None else torch.tensor(v, dtype=D)
    s = law(crossed=as_tensor(crossed), tail=as_tensor(tail))
    assert float(torch.exp(s.log_masses()).sum()) == pytest.approx(1, abs=1e-12)
    risks = [float(s.risk(h)) for h in (0, 1, 60, 299, 300, 600, 900, 5000)]
    assert all(a <= b for a, b in zip(risks, risks[1:])) and risks[-1] <= 1
    limit = 12 * 60.0
    grid = np.linspace(0, limit, 200001)
    area = integrate.trapezoid(np.exp(s.log_survival(torch.from_numpy(grid)).numpy()), grid)
    assert float(s.restricted_mean()) == pytest.approx(area, rel=1e-6)
    for level in (0.2, 0.5, 0.9):
        q = float(s.quantile(level))
        if q > 0:
            assert float(s.risk(q)) == pytest.approx(level, abs=1e-9)
    # an interval that is one bin has the mass of the bin, and neighbouring intervals add up
    a, b, c = (torch.tensor(v, dtype=D) for v in (120.0, 180.0, 400.0))
    m = lambda l, u: float(torch.exp(-s.nll("interval", l, u)))
    assert m(a, c) == pytest.approx(m(a, b) + m(b, c), rel=1e-10)
    assert float(s.nll("observed", torch.tensor(150.0))) == pytest.approx(-math.log(m(a, b)), rel=1e-10)


def test_an_interval_that_includes_zero_contains_the_mass_at_zero():
    s = law(crossed=torch.tensor(-1.0, dtype=D))
    whole = float(torch.exp(-s.nll("interval", torch.tensor(-30.0, dtype=D), torch.tensor(60.0, dtype=D))))
    assert whole == pytest.approx(float(s.risk(60.0)), rel=1e-12)
    now = float(torch.exp(-s.nll("interval", torch.tensor(-30.0, dtype=D), torch.tensor(0.0, dtype=D))))
    assert now == pytest.approx(expit(-1.0), rel=1e-12)


def test_far_tails_keep_a_finite_score_and_gradient():
    z = torch.full((40,), -30.0, dtype=D, requires_grad=True)
    v = scores.SurvivalLaw(z, 60.0).nll("interval", torch.tensor(2000.0, dtype=D), torch.tensor(2100.0, dtype=D))
    v.backward()
    assert torch.isfinite(v) and torch.isfinite(z.grad).all()
    with pytest.raises(ArithmeticError):
        scores.logdiffexp(torch.tensor(-1.0, dtype=D), torch.tensor(-1.0, dtype=D))


def test_student_score_is_the_density_in_micrometres():
    m, raw, sd, mean, y = 0.4, -0.3, 37.0, 80.0, 131.0
    s = float(scores.student_scale(torch.tensor(raw)))
    ours = float(scores.student_nll(torch.tensor(m), torch.tensor(s), torch.tensor((y - mean) / sd), sd))
    assert ours == pytest.approx(-student.logpdf(y, 5, mean + m * sd, s * sd), rel=1e-6)


def test_ordinal_cutpoints_start_at_the_training_frequencies():
    raw = scores.cutpoints_from((30, 50, 20))
    p = torch.exp(heads._ordinal(torch.cat([torch.zeros(1, dtype=D), raw.double()])))
    assert p.numpy() == pytest.approx(np.array([31, 51, 21]) / 103, abs=2e-3)


def test_divergence_is_the_gain_a_calibrated_forecast_expects():
    """E over the forecast with the source of (loss without - loss with) equals the KL divergence"""
    fit = targets.TaskFit(mean=80, sd=30, counts=(3, 4, 5), bins=12)
    g = torch.Generator().manual_seed(1)
    for name, classes in (("grade.synthetic", 3), ("damage.synthetic", 3)):
        t = registry.task(name)
        a, b = (torch.randn(1, 1, classes, generator=g, dtype=D) for _ in range(2))
        l = lambda p, y: heads.losses(t, fit, p, targets.Target(torch.tensor([1]), *(torch.tensor([float(y)], dtype=D),) * 3, torch.tensor([60.0], dtype=D)))[0, 0]
        p = [math.exp(-float(l(a, y))) for y in range(classes)]
        assert sum(p) == pytest.approx(1)
        assert sum(q * float(l(b, y) - l(a, y)) for y, q in enumerate(p)) == pytest.approx(float(heads.divergence(t, fit, a, b)[0, 0]), rel=1e-9)
    t = registry.task("life.synthetic")
    a, b = (torch.randn(14, generator=g, dtype=D) for _ in range(2))
    pa, pb = (heads.law(t, fit, v).log_masses()[1:] for v in (a, b))  # no mass at zero: these landmarks lie before the event
    assert float(heads.divergence(t, fit, a, b)) == pytest.approx(float((torch.exp(pa) * (pa - pb)).sum()), rel=1e-9)
    w = registry.task("wear.synthetic")
    a, b = torch.tensor([0.2, 0.1], dtype=D), torch.tensor([-0.4, 0.8], dtype=D)
    sa, sb = (float(scores.student_scale(v[1])) for v in (a, b))
    f = lambda y: student.pdf(y, 5, 0.2, sa) * (student.logpdf(y, 5, 0.2, sa) - student.logpdf(y, 5, -0.4, sb))
    assert float(heads.divergence(w, fit, a, b)) == pytest.approx(integrate.quad(f, -80, 80, limit=400)[0], rel=2e-2)


def test_horizon_loss_is_scored_only_where_the_status_is_known():
    t, fit = registry.task("life.synthetic"), targets.TaskFit(bins=12, landmarks_free=False)
    p = torch.randn(4, 1, 14, generator=torch.Generator().manual_seed(2), dtype=D)
    f = lambda *v: torch.tensor(v, dtype=D)
    y = targets.Target(torch.tensor([targets.INTERVAL, targets.INTERVAL, targets.CENSORED, targets.CENSORED]), f(*[math.nan] * 4), f(100, 250, 700, 200), f(200, 400, math.inf, math.inf), f(*[60] * 4))
    l = heads.losses(t, fit, p, y, 300.0)[:, 0]
    risk = heads.law(t, fit, p[:, 0]).risk(300.0)
    assert float(l[0]) == pytest.approx(-math.log(float(risk[0]))) and float(l[2]) == pytest.approx(-math.log(1 - float(risk[2])))
    assert torch.isnan(l[1]) and torch.isnan(l[3])


def test_onset_looks_multiply_to_the_episode():
    """Scoring look by look equals the likelihood of the episode, however the looks are spaced"""
    t, fit = registry.task("onset.synthetic"), targets.TaskFit()
    when = np.array([0., 100, 150, 400, 460])
    z = torch.randn(5, 1, 1, generator=torch.Generator().manual_seed(3), dtype=D)
    lower, upper = 150.0, 400.0  # normal at the third look, abnormal at the fourth
    k = [0, 1, 2]
    y = targets.Target(torch.full((3,), targets.INTERVAL), torch.full((3,), math.nan, dtype=D), torch.from_numpy(lower - when[k]), torch.from_numpy(upper - when[k]), torch.from_numpy(np.diff(when)[k]))
    by_look = float(heads.losses(t, fit, z[:3], y).sum())
    A = scores.onset_log_survival(z[:4, 0, 0], torch.from_numpy(np.diff(when)))
    assert by_look == pytest.approx(float(scores.onset_nll(A, "interval", 2, 3)), rel=1e-10)
    assert torch.isfinite(heads.losses(t, fit, z, targets.Target(torch.zeros(5, dtype=torch.int64), *(torch.full((5,), math.nan, dtype=D),) * 4))).sum() == 0


def test_an_onset_known_to_the_second_is_scored_by_its_density():
    """Looks add up to the episode; the density is the limit of ever shorter brackets; and with the chance of no onset at all it integrates to one"""
    t, fit = registry.task("onset.synthetic"), targets.TaskFit()
    when = np.array([0., 100, 150, 400, 460])
    z, at, k = torch.randn(4, generator=torch.Generator().manual_seed(3), dtype=D), 230.0, [0, 1, 2]
    v = torch.from_numpy(at - when[k])
    y = targets.Target(torch.full((3,), targets.OBSERVED), v, v, v, torch.from_numpy(np.diff(when)[k]))
    gaps = torch.from_numpy(np.diff(when))
    whole = float(scores.onset_exact(z, gaps, at))
    assert float(heads.losses(t, fit, z[:3, None, None], y).sum()) == pytest.approx(whole, rel=1e-10)
    rate = lambda s: float(torch.nn.functional.softplus(z[int(np.searchsorted(when[1:], s))])) / 60
    log_s = lambda s: -sum(float(torch.nn.functional.softplus(z[j])) / 60 * (min(s, when[j + 1]) - when[j]) for j in range(4) if s > when[j])
    assert whole == pytest.approx(-log_s(at) - math.log(rate(at)), rel=1e-12)
    grid = np.linspace(0, 460, 46001)[1:] - 0.005
    assert sum(math.exp(-float(scores.onset_exact(z, gaps, s))) for s in grid[::50]) * 0.5 == pytest.approx(1 - math.exp(log_s(460.0)), rel=5e-3)
    with pytest.raises(ValueError, match="outside"):
        scores.onset_exact(z, gaps, 461.0)


def test_log_weights_do_not_underflow():
    w = np.array([-1000., -1001., -1002.])
    p = torch.softmax(torch.from_numpy(w), 0).numpy()
    assert p == pytest.approx(np.exp(w - logsumexp(w))) and p.sum() == pytest.approx(1)


def test_every_question_without_an_answer_has_its_reason():
    """Regression: the list ended before the lifetime, so no forecast on MATWI or CWRU said why it has none. The synthetic cohort has a lifetime and hid it."""
    types = lambda d: {t.type for t in registry.tasks_of(d)}
    assert registry.unsupported("matwi", types("matwi"))["life"] == "no_cutting_seconds_published" and registry.unsupported("cwru", types("cwru"))["life"] == "not_run_to_failure"
    for d in registry.SOURCES:
        assert set(registry.unsupported(d, types(d))) | types(d) == {"status", "onset", "wear", "grade", "damage", "fault", "crossed", "life"}
    # where a lifetime exists the list is what it was, and with it the digest of a sealed forecast
    before = lambda d: [(t, registry.reason(d, t)) for t in registry.QUERY_TYPES[:7] if t not in types(d)]
    assert all(list(registry.unsupported(d, types(d)).items()) == before(d) for d in ("synthetic", "nonastreda", "nasa", "xjtu")) and before("synthetic") == [("crossed", "no_label_on_this_data_set")]


def test_controls_of_pretraining_are_in_the_report(tmp_path):
    """Regression: seven controls were trained in every fold and no table read them"""
    rows = [SimpleNamespace(stage=s, candidate=c, scope=dict(fold=2), seed=17, output=f"{s}/{c or 'registered'}") for s, c in (("pretrain", ""), ("pretrain", "timestamps"), ("pretrain", "shuffled"), ("train", ""))]
    for i, r in enumerate(rows[:2]):
        common.write(tmp_path / r.output / "history.json", json.dumps(dict(result=dict(epoch=4, best=1.0 + i), support=dict(mask=dict(sum=3.0, weight=2.0, support=7, mean=1.5)))))
        common.status(tmp_path / r.output, "SUCCEEDED", run_id=str(i))
    found = report.pretraining(rows, tmp_path)
    assert [(r["control"], r["validation"], r["mask"], r["support/mask"]) for r in found] == [("", 1.0, 1.5, 7), ("timestamps", 2.0, 1.5, 7)]  # the third one was not finished


def test_a_task_of_two_data_sets_has_a_row_for_each():
    """Regression: 15 bearings of one data set and 10 of another were one mean"""
    of = lambda per: dict(loss=dict(per_asset=per, assets=len(per), mean=float(np.mean([*per.values()]))))
    rows = report.overview({("fault.bearing", "v3", "natural"): dict(queries=4, failed=0, summary=of({"cwru/a": 1.0, "xjtu/a": 2.0, "xjtu/b": 4.0})),
                            ("life.xjtu", "v3", "natural"): dict(queries=2, failed=0, summary=of({"xjtu/a": 2.0}))})
    assert [(r["task"], r.get("dataset"), r["loss"], r["assets"]) for r in rows] == [("fault.bearing", None, pytest.approx(7 / 3), 3), ("fault.bearing", "cwru", 1.0, 1), ("fault.bearing", "xjtu", 3.0, 2),
                                                                                    ("life.xjtu", None, 2.0, 1)]
