"""The released numbers belong to the sealed forecasts, and a separate process gets the same ones."""

import csv
import json
import subprocess
import sys

from scripts.build_release import RELEASE
from scripts.predict_outer import CONFIG, OUT
from wp10_hcdg import eval as ev
from wp10_hcdg.adapters import source

SEAL = json.loads((OUT / "SEAL.json").read_text(encoding="utf-8"))


def git(*a):
    return subprocess.run(["git", *a], cwd=source.ROOT, capture_output=True, text=True, check=True).stdout.strip()


def test_sealed_files_configuration_and_folds_are_unchanged():
    assert len(ev.sealed(OUT)) == 10
    assert SEAL["config_sha256"] == ev.digest(CONFIG) and SEAL["folds_sha256"] == ev.digest(source.ROOT / "data/folds.json")


def test_the_seal_was_committed_before_any_outer_score():
    sealed, scored = (git("log", "--diff-filter=A", "--format=%H", "--", p).splitlines()[-1]
                      for p in ("data/predictions/SEAL.json", "docs/hcdg/results/step-10-outer.json"))
    assert sealed != scored
    subprocess.run(["git", "merge-base", "--is-ancestor", SEAL["commit"], sealed], cwd=source.ROOT, check=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", sealed, scored], cwd=source.ROOT, check=True)


def test_no_forecast_was_fitted_on_its_own_tool():
    for d in ev.sealed(OUT).values():
        assert d["tool"] not in d["fit"] and len(set(d["fit"])) == 9


def test_a_separate_process_recomputes_every_number():
    subprocess.run([sys.executable, "-I", "-B", "scripts/recompute_outer.py"], cwd=source.ROOT, check=True, capture_output=True)


def test_released_hashes_and_excluded_queries():
    hashes = json.loads((RELEASE / "hashes.json").read_text(encoding="utf-8"))
    assert {n: ev.digest(source.ROOT / n) for n in hashes["sha256"]} == hashes["sha256"]
    assert hashes["predictions"] == SEAL["files"]
    with open(RELEASE / "excluded_queries.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 512 - 357
