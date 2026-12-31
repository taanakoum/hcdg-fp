"""Every arm of II.7 is the arm it is compared with, but for one declared thing, and that thing does something."""

import dataclasses

import numpy as np
import torch

# the settings in which an arm may differ from the arm it is compared with; one line of II.7 each
ONE = dict(a43_continuous="model.jumps", a41="model.law", a42="model.law", no_memory="model.memory", steady_memory="model.memory", constant_diffusion="model.diffusion", one_regime="model.regimes",
           rate_experts="model.rate", no_individual="model.individual", wide_bounds="model.bound", no_graph="history.encoder", shuffled_graph="history.encoder", no_rate_evidence="emission.rate_evidence",
           shuffled_rate="emission.shuffled_rate", tilted_increments="posterior.tilt", cde_guide="history.guide", grud_guide="history.guide", particle_training="estimator", baseline_posterior="posterior.kind",
           student_observation="emission.kind", flow_observation="emission.kind", no_lasting_error="emission.lasting", gaussian_observation="emission.components", imputed_event="losses.event_target",
           no_event="losses.weights.event", no_branches="losses.weights.resid losses.weights.rank losses.weights.align", no_ssl="losses.weights.ssl", coarse_mesh="model.mesh model.max_step",
           fine_mesh="model.mesh model.max_step", long_step="losses.weights.resolution", end_to_end="route", direct_survival="rival", flow_matching="rival", flow_matching_a41="rival.imputer",
           flow_matching_none="rival.imputer", diffusion="rival", zero_calibration="emission.calibration", shared_calibration="emission.calibration", support_adapter="model.support")


def flat(d, path=""):
    return {p: v for k, x in d.items() for p, v in (flat(x, f"{path}{k}.") if isinstance(x, dict) and x else {f"{path}{k}": x}).items()}


def test_every_arm_changes_the_declared_setting_and_no_other(small):
    arms = small.config.arms["arms"]
    ours = {n for n, a in arms.items() if a["version"] == "4" and n != "a43"}
    assert ours == set(ONE)
    for n in ours:
        a, b = flat(small.config.arm(n)), flat(small.config.arm(arms[n]["against"]))
        other = {k for k in a.keys() | b.keys() if a.get(k, "not given") != b.get(k, "not given")}  # an imputer that is not given is the main arm; None is none
        assert other and all(any(k == p or k.startswith(p + ".") for p in ONE[n].split()) for k in other), (n, other)


def test_every_arm_can_be_built_and_only_its_own_part_changes_size(small):
    count = {}
    for n in ["a43", *ONE]:
        m, _ = small.make(n)
        count[n] = {k: v["trainable"] for k, v in m.count().items()}
        assert all(torch.isfinite(p).all() for p in m.parameters()), n
    whole = count["a43"]
    where = {n: {k for k in whole.keys() | c.keys() if whole.get(k) != c.get(k)} for n, c in count.items()}
    for n in ("no_graph", "cde_guide", "grud_guide"):
        assert where[n] == {"history"}, (n, where[n])
    for n in ("student_observation", "flow_observation", "gaussian_observation", "no_lasting_error", "zero_calibration"):
        assert where[n] == {"emission"}, (n, where[n])
    assert where["baseline_posterior"] >= {"proposal"} and where["long_step"] == {"long_step"}
    for n in ("shuffled_graph", "shared_calibration", "shuffled_rate", "imputed_event", "no_event", "no_ssl", "end_to_end", "tilted_increments"):
        assert not where[n] - {"proposal"}, (n, where[n])  # the same parts, used in another way
    assert whole["emission"] - count["no_rate_evidence"]["emission"] == small.make("a43")[0].emission.trend.numel()  # what belongs to the changes alone does not learn where they are not read


def test_the_three_calibrations_are_what_their_names_say(small):
    local, shared, zero = (small.make(n)[0].emission for n in ("a43", "shared_calibration", "zero_calibration"))
    f = local.family.tolist()
    assert len(set(f)) < len(f)  # the made-up source has families with several views, or nothing could be shared
    assert local.row.tolist() == list(range(len(f))) and shared.row.tolist() == [f.index(k) for k in f]
    names = ("slope", "shift", "log_width", "trend")
    assert all(getattr(local, k).requires_grad and getattr(shared, k).requires_grad and not getattr(zero, k).requires_grad for k in names)
    assert bool((zero.slope == 1).all() and (zero.shift == 0).all() and (zero.log_width == 0).all() and (zero.trend == 0).all())


def test_the_graph_controls_read_the_same_readings_in_another_way(small):
    from wp12_research.v4.emissions import SCALE
    from wp12_research.v4.history import Inputs
    T, out, numbers = small.tools, {}, {}
    x = Inputs.of(T.events[:1], T.proxies[:1], small.up.data.scaler, SCALE)
    e = T.events[0]
    last = int(np.argmax(e.release))
    before = e.release < e.release[last]
    y = x.features.clone()
    y[:, last, 0] += 3
    for n in ("a43", "shuffled_graph", "no_graph"):
        m = small.make(n)[0].eval()
        m.history.encoder.window = 3  # of 16; the made-up tools have fewer readings than that, and then there is nothing to choose
        with torch.no_grad():
            lo, hi = m.history(x)
            again = m.history(dataclasses.replace(x, features=y))[1]
        assert torch.isfinite(hi).all() and hi.shape == lo.shape
        # a reading of the end changes nothing before it, whatever the encoder, and something after it
        assert torch.allclose(again[0, before], hi[0, before], atol=1e-6) and not torch.allclose(again[0, last], hi[0, last], atol=1e-5), n
        out[n], numbers[n] = hi[0], {k: v.clone() for k, v in m.history.encoder.state_dict().items()}
    a, b = numbers["a43"], numbers["shuffled_graph"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)  # equal numbers, other neighbours
    assert not torch.allclose(out["a43"], out["shuffled_graph"], atol=1e-4)
