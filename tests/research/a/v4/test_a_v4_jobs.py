"""The job list of V4 (I.1 point 5, III.2) on two made-up splits: every arm is in it, nothing twice, and nothing runs before what it stands on."""

import collections
import dataclasses

import pytest
from p14_common.contracts import Asset, ContractError
from p14_common.splits import FitScope
from wp12_research.v4 import circumstances, config, jobs


@pytest.fixture(scope="module")
def made():
    c = config.read("configs/research/a/v4/full.yaml")
    a = [Asset("nonastreda", f"nonastreda/T{i}") for i in range(1, 11)]
    scopes = [FitScope("development", tuple(v for v in a if v not in (a[k], a[k + 1])), (a[k],), (a[k + 1],), k) for k in range(2)]
    scopes.append(FitScope("development", tuple(v for v in a if v not in (a[0], a[2])), (a[0],), (a[2],), 1))  # the first tool once more, in another pair
    return c, scopes, jobs.manifest(c, "f" * 64, "0" * 40, scopes)


def test_rows_are_unique_know_their_needs_and_no_wave_waits_for_a_later_one(made):
    _, _, lists = made
    rows = [r for v in lists.values() for r in v]
    ids = [r.run_id for r in rows]
    assert len(set(ids)) == len(ids) and tuple(lists) == jobs.WAVES
    seen = set()
    for r in rows:  # the lists can be worked through from the top
        assert set(r.depends_on) <= seen, (r.stage, r.candidate)
        seen.add(r.run_id)


def test_every_arm_is_forecast_audited_and_compared_from_the_same_wear_with_every_seed(made):
    c, scopes, lists = made
    arms = {n for n, a in c.arms["arms"].items() if a["version"] == "4"}
    seeds, count = c.full["seeds"], collections.Counter((r.stage, r.candidate, r.seed, r.scenario.split("+")[0] if r.stage == "forecast" else "") for v in lists.values() for r in v)
    for arm in arms:
        for seed in seeds:
            for what in (("audit", ""), ("forecast", c.full["scenarios"][0]), ("forecast", "matched")):
                assert count[what[0], arm, seed, what[1]] == len(scopes), (arm, seed, what)


def test_the_campaign_holds_what_the_plan_requires_and_real_tools_come_first(made):
    c, scopes, lists = made
    audits = {w: collections.Counter((r.candidate, r.seed) for r in lists[w] if r.stage == "audit") for w in jobs.WAVES}
    early = (c.main, "no_rate_evidence", "a41", "a42")
    assert audits["wave1"] == {(n, 17): 2 for n in early}  # one split per tool, though one tool stands in two pairs
    assert audits["wave2"] == {(n, s): 2 for n in early for s in (43, 101)}
    assert audits["wave3"] == {(n, 17): 2 for n in jobs.REQUIRED} | {("a43_continuous", s): 2 for s in (43, 101)} and len(set(jobs.REQUIRED)) == len(jobs.REQUIRED)
    # II.7: no jumps, no memory, constant diffusion, one regime, no individual effect, no graph, no rate evidence, shuffled rate, baseline against learned posterior, Gaussian against
    # mixture against flow observation, direct survival, flow matching, diffusion, zero against local against shared calibration; beside them the joint path of II.6
    assert {*jobs.REQUIRED, *early} == {"a43", "a41", "a42", "a43_continuous", "no_memory", "constant_diffusion", "one_regime", "no_individual", "no_graph", "shuffled_graph", "no_rate_evidence", "shuffled_rate", "particle_training", "baseline_posterior",
                                        "gaussian_observation", "flow_observation", "direct_survival", "flow_matching", "diffusion", "zero_calibration", "shared_calibration", "end_to_end"}
    assert audits["wave4"] == {(n, 17): 2 for n in jobs.COMPARED} and not set(jobs.COMPARED) & {*jobs.REQUIRED, *early}
    assert {r.seed for r in lists["wave5"][:200] if r.stage == "forecast"} <= {43, 101}  # the optional wave begins with the seeds that III.2 names
    core = [r for w in jobs.WAVES[:3] for r in lists[w]]
    made_up = [bool(r.budget.get("synthetic")) for w in jobs.PLANNED for r in lists[w]]
    assert made_up == sorted(made_up) and any(made_up)
    assert max(i for i, r in enumerate(core) if r.candidate != "end_to_end" and r.stage not in ("physics", "reader")) < min(i for i, r in enumerate(core) if r.candidate == "end_to_end" and r.stage == "copy" and r.scenario == "all")
    pairs = {(r.scope["fold"], r.scope["predict"][0][1]) for w in jobs.WAVES[:2] for r in lists[w] if r.stage == "forecast" and r.candidate == c.main and r.seed == 17 and r.scenario.startswith("natural")}
    assert len(pairs) == len(scopes)  # the main arm on every registered pair, as the earlier models were


def test_every_declared_circumstance_and_study_belongs_to_the_campaign(made):
    c, scopes, lists = made
    asked = {(r.candidate, n) for r in lists["wave3"] if r.stage == "forecast" for n in r.scenario.split("+")}
    declared = {n for v in c.arms["interventions"].values() for n in v}
    assert declared and {(c.main, n) for n in declared} <= asked
    for n in {n for v in lists.values() for r in v if r.stage == "forecast" for n in r.scenario.split("+")}:
        circumstances.check(n)
    done = {(r.stage, r.candidate) for r in lists["wave3"]}
    laws = (c.main, "a41", "a42", "a43_continuous")
    assert {*((s, n) for s in jobs.STUDIES for n in laws if (s, n) != ("refine", "a42")), *(("converge", n) for n in jobs.PROPOSALS)} == {v for v in done if v[0] in jobs.STUDIES}
    assert {n for a, n in asked if a == jobs.ALIKE == "no_rate_evidence"} == declared


def test_made_up_tools_stand_behind_the_real_ones_in_the_last_wave_of_the_plan(made):
    c, _, lists = made
    late = [r for r in lists["wave4"] if r.budget.get("synthetic")]
    assert sum(r.stage == "recovery" for r in late) == len(jobs.RECOVERY["worlds"]) * 2 * jobs.RECOVERY["cohorts"] and {("coarse", "long_step")} <= {(r.stage, r.candidate) for r in lists["wave4"]}
    sudden = [r for r in late if r.stage == "sudden"]
    assert {(r.candidate, r.scenario) for r in sudden} == {(a, f"{w}-{k}") for a in (c.main, "a43_continuous") for w in ("rare-jumps", "noise-spikes", "standstills", "fast-smooth", "no-jumps") for k in range(3)} and len(sudden) == 30
    assert any(r.scenario == "reverse-25" and r.candidate == "diffusion" for r in lists["wave4"])
    for r in sudden:
        jobs.check(r, c)


def test_pools_take_wave_after_wave_and_what_an_early_row_needs_comes_with_it(made):
    _, _, lists = made
    first = jobs.ranks([r for v in lists.values() for r in v])
    for i, w in enumerate(jobs.WAVES, 1):
        assert {first[r.run_id][0] for r in lists[w]} == {i}


def test_one_split_per_tool_follows_the_folds_and_reads_nothing_else():
    a = [Asset("nonastreda", f"nonastreda/T{i}") for i in range(1, 5)]
    every = [FitScope("inner", tuple(v for v in a if v not in (p, a[f])), (p,), (a[f],), f) for f in range(4) for p in a if p != a[f]]
    ones = jobs.run.one_per_tool(every)
    assert [(s.fold, s.predict[0]) for s in ones] == [(f, a[(f + 1) % 4]) for f in range(4)]


def test_the_end_to_end_arm_waits_for_copies_that_know_nothing_of_what_they_read(made):
    c, scopes, lists = made
    by = {r.run_id: r for v in lists.values() for r in v}
    s = scopes[0].digest
    arm = next(n for n, a in c.arms["arms"].items() if a["version"] == "4" and c.arm(n)["route"] == "end_to_end")
    rows = {r.scenario: r for r in lists["wave3"] if r.stage == "copy" and r.candidate == arm and r.seed == 17 and r.scope["predict"][0][1] == scopes[0].predict[0].name}
    assert set(rows) == {*(f"{kind}-{k}" for kind in ("watched", "inner", "applied") for k in range(4)), "all"} and s
    fit = rows["all"].scope["fit"]
    copies = lambda name: {by[d].scenario for d in rows[name].depends_on if by[d].stage == "copy"}
    readers = lambda name: [by[d] for d in rows[name].depends_on if by[d].stage == "reader"]
    assert copies("all") == {f"watched-{j}" for j in range(4)}
    for k in range(4):
        part = [fit[i] for i in range(2 * k, 2 * k + 2)]
        assert copies(f"applied-{k}") == {f"inner-{k}"} and not copies(f"inner-{k}") | copies(f"watched-{k}")
        assert [{len(r.scope["fit"]) for r in readers(f"{kind}-{k}")} for kind in ("watched", "inner", "applied")] == [{8, 6}, {8, 4}, {8, 6}]
        own = [r for r in readers(f"inner-{k}") if len(r.scope["fit"]) == 4] + [r for r in readers(f"applied-{k}") if len(r.scope["fit"]) == 6]
        assert len(own) == 2 and not any(p in r.scope["fit"] for r in own for p in part)  # nothing that has seen the part
    tuned = next(r for r in lists["wave3"] if r.stage == "encoders" and r.seed == 17 and r.scope["predict"][0][1] == scopes[0].predict[0].name)
    assert {by[d].scenario for d in tuned.depends_on} == {*(f"applied-{k}" for k in range(4)), "all"}


def test_readers_without_the_tools_that_choose_epochs_are_rows_of_their_own(made):
    c, scopes, lists = made
    by = {r.run_id: r for v in lists.values() for r in v}
    start = next(r for r in lists["wave1"] if r.stage == "synthetic" and r.candidate == c.main and r.seed == 17)
    fits = [set(map(tuple, by[d].scope["fit"])) for d in start.depends_on]
    held = {("nonastreda", n if "/" in n else f"nonastreda/{n}") for n in start.budget["monitor"]}
    assert len(fits) == 2 and min(map(len, fits)) == 6 and len(held) == 2 and not min(fits, key=len) & held
    assert all(not {tuple(v) for v in r.scope["fit"]} & {tuple(v) for v in (*r.scope["predict"], *r.scope["sealed"])} for v in lists.values() for r in v)


def test_a_row_made_from_other_settings_is_refused(made):
    c, _, lists = made
    r = next(r for r in lists["wave1"] if r.stage == "forecast")
    jobs.check(r, c)
    with pytest.raises(ContractError, match="other settings"):
        jobs.check(dataclasses.replace(r, config_digest="0" * 64), c)


def test_the_plan_never_starts_a_row_early_and_more_places_never_take_longer(made):
    _, _, lists = made
    rows, t = lists["wave1"], dict.fromkeys(("other",), 600.0)
    few, many = (jobs.plan(rows, t, cards, 8) for cards in (1, 4))
    assert many["hours"] < few["hours"] and many["hours"] >= 600.0 / 3600 * max(jobs.heights(rows).values()) - 1e-9
