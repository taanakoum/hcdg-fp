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
    return c, scopes, jobs.manifest(c, "f" * 64, "0" * 40, scopes)


def test_rows_are_unique_know_their_needs_and_the_first_tier_stands_alone(made):
    _, _, lists = made
    rows = [r for v in lists.values() for r in v]
    ids = [r.run_id for r in rows]
    assert len(set(ids)) == len(ids) and list(lists) == ["upstream", "tier1", "tier2"]
    seen = set()
    for r in rows:  # a list can be worked through from the top
        assert set(r.depends_on) <= seen, (r.stage, r.candidate)
        seen.add(r.run_id)
    own = {r.run_id for k in ("upstream", "tier1") for r in lists[k]}
    assert all(set(r.depends_on) <= own for r in lists["tier1"])


def test_every_arm_is_forecast_audited_and_compared_from_the_same_wear_with_every_seed(made):
    c, scopes, lists = made
    rows = [r for k in ("tier1", "tier2") for r in lists[k]]
    arms = {n for n, a in c.arms["arms"].items() if a["version"] == "4"}
    seeds, count = c.full["seeds"], collections.Counter((r.stage, r.candidate, r.seed, r.scenario.split("+")[0] if r.stage == "forecast" else "") for r in rows)
    for arm in arms:
        for seed in seeds:
            for what in (("audit", ""), ("forecast", c.full["scenarios"][0]), ("forecast", "matched")):
                assert count[what[0], arm, seed, what[1]] == len(scopes), (arm, seed, what)
    first = {(r.candidate, r.seed) for r in lists["tier1"] if r.stage == "audit"}
    primary = {n for n in arms if c.arms["arms"][n]["group"] == "primary"} | {c.main}
    assert first == {(n, seeds[0]) for n in arms} | {(n, s) for n in primary for s in seeds}


def test_every_declared_circumstance_and_study_is_in_the_first_tier(made):
    c, scopes, lists = made
    asked = {(r.candidate, n) for r in lists["tier1"] if r.stage == "forecast" for n in r.scenario.split("+")}
    declared = {n for v in c.arms["interventions"].values() for n in v}
    assert declared and {(c.main, n) for n in declared} <= asked and ("diffusion", "reverse-25") in asked
    for n in {n for _, n in asked}:
        circumstances.check(n)
    done = {(r.stage, r.candidate) for r in lists["tier1"]}
    assert ("coarse", "long_step") in done and {(s, c.main) for s in ("converge", "refine", "coarse")} <= done
    assert sum(r.stage == "recovery" for r in lists["tier1"]) == len(jobs.RECOVERY["worlds"]) * 2 * jobs.RECOVERY["cohorts"]
    sudden = [r for r in lists["tier1"] if r.stage == "sudden"]
    assert {(r.candidate, r.scenario) for r in sudden} == {(a, f"{w}-{k}") for a in (c.main, "a43_continuous") for w in ("rare-jumps", "noise-spikes", "standstills", "fast-smooth", "no-jumps") for k in range(3)} and len(sudden) == 30
    for r in sudden:
        jobs.check(r, c)


def test_the_end_to_end_arm_waits_for_copies_that_know_nothing_of_what_they_read(made):
    c, scopes, lists = made
    by = {r.run_id: r for v in lists.values() for r in v}
    s = scopes[0].digest
    arm = next(n for n, a in c.arms["arms"].items() if a["version"] == "4" and c.arm(n)["route"] == "end_to_end")
    rows = {r.scenario: r for r in lists["tier1"] if r.stage == "copy" and r.candidate == arm and r.seed == 17 and r.scope["predict"][0][1] == scopes[0].predict[0].name}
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
    tuned = next(r for r in lists["tier1"] if r.stage == "encoders" and r.seed == 17 and r.scope["predict"][0][1] == scopes[0].predict[0].name)
    assert {by[d].scenario for d in tuned.depends_on} == {*(f"applied-{k}" for k in range(4)), "all"}


def test_readers_without_the_tools_that_choose_epochs_are_rows_of_their_own(made):
    c, scopes, lists = made
    by = {r.run_id: r for v in lists.values() for r in v}
    start = next(r for r in lists["tier1"] if r.stage == "synthetic" and r.candidate == c.main and r.seed == 17)
    fits = [set(map(tuple, by[d].scope["fit"])) for d in start.depends_on]
    held = {("nonastreda", n if "/" in n else f"nonastreda/{n}") for n in start.budget["monitor"]}
    assert len(fits) == 2 and min(map(len, fits)) == 6 and len(held) == 2 and not min(fits, key=len) & held
    assert all(not {tuple(v) for v in r.scope["fit"]} & {tuple(v) for v in (*r.scope["predict"], *r.scope["sealed"])} for v in lists.values() for r in v)


def test_a_row_made_from_other_settings_is_refused(made):
    c, _, lists = made
    r = next(r for r in lists["tier1"] if r.stage == "forecast")
    jobs.check(r, c)
    with pytest.raises(ContractError, match="other settings"):
        jobs.check(dataclasses.replace(r, config_digest="0" * 64), c)


def test_the_plan_never_starts_a_row_early_and_more_places_never_take_longer(made):
    _, _, lists = made
    rows, t = lists["upstream"] + lists["tier1"], dict.fromkeys(("other",), 600.0)
    few, many = (jobs.plan(rows, t, cards, 8) for cards in (1, 4))
    assert many["hours"] < few["hours"] and many["hours"] >= 600.0 / 3600 * max(jobs.heights(rows).values()) - 1e-9
