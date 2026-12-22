"""Step 1: data loading refuses altered files, and the label audits are reproducible and able to detect errors."""

import ast
import copy
import json
import subprocess
import sys

import numpy as np
import pytest

from scripts import audit_units, audit_wear_lags
from wp10_hcdg.adapters import outcomes, source


@pytest.fixture(scope="module")
def wear():
    return outcomes.wear()


def test_lag_table_matches_the_handbook(wear):
    assert audit_wear_lags.handbook_differences(audit_wear_lags.table(wear)) == []


@pytest.mark.parametrize("damage", ["swap", "truncate", "smoothed"])
def test_lag_table_detects_damaged_labels(wear, damage):
    bad = copy.deepcopy(wear)
    if damage == "swap":
        a, b = bad["T5"][10], bad["T5"][11]
        a["wear_um"], b["wear_um"] = b["wear_um"], a["wear_um"]
    elif damage == "truncate":
        bad["T5"].pop()
    else:
        for rows in bad.values():
            for r in rows:
                r["wear_um"] = r["wear_smoothed_um"]
    assert audit_wear_lags.handbook_differences(audit_wear_lags.table(bad))


def test_stored_audits_match_a_fresh_run(wear):
    stored = json.loads(audit_wear_lags.OUT.read_text(encoding="utf-8"))
    assert stored["all_readings"] == audit_wear_lags.table(wear)
    assert json.loads(audit_units.OUT.read_text(encoding="utf-8"))["force"] == audit_units.force_tests()


def test_wear_audit_matches_a_fresh_run(wear):
    stored = json.loads(audit_units.OUT.read_text(encoding="utf-8"))["wear"]
    fresh = json.loads(json.dumps(audit_units.wear_tests(wear)))
    assert stored["odd_even_p"] == fresh["odd_even_p"]
    for model, v in fresh["leave_run_out_rmse_um"].items():
        assert v["mean"] == pytest.approx(stored["leave_run_out_rmse_um"][model]["mean"], rel=1e-9)


def test_photo_contrast_detects_a_planted_unit_and_ignores_noise():
    rng = np.random.default_rng(0)
    noise = [rng.normal(0, 0.05, (4, 4)) for _ in range(40)]
    assert audit_units.same_unit_contrast(noise, rng)[1] > 0.05
    planted, p = audit_units.same_unit_contrast([m + 0.1 * np.eye(4) for m in noise], rng)
    assert p < 0.01 and planted == pytest.approx(0.1, abs=0.03)


def test_leave_run_out_separates_the_unit_models():
    rng = np.random.default_rng(1)
    T = np.arange(48, dtype=float).reshape(12, 4) * 100 + 100
    base = 20 + 25 * T / 1000 + rng.normal(0, 1, T.shape)
    score = {k: {m: audit_units.leave_run_out(Y, T, m) for m in ("none", "offset", "offset+slope")}
             for k, Y in dict(offset=base + [-15, 5, 0, 10], slope=base + T / 1000 * [-8, 6, 0, 9]).items()}
    assert score["offset"]["offset"] < 0.3 * score["offset"]["none"]
    assert score["slope"]["offset+slope"] < 0.6 * score["slope"]["offset"]


def test_altered_bytes_are_refused(tmp_path):
    path, expected = source.overlay_spec("folds.json")
    copy_ = tmp_path / "folds.json"
    copy_.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        source.read_verified(copy_, expected)


@pytest.mark.parametrize("bad", ["T1R2B5/end", "T0R1B1/end", "R1B1/end", "T1R2B1/later", ""])
def test_unknown_pass_identifiers_are_refused(bad):
    with pytest.raises(ValueError):
        source.parse_pass(bad)


def test_label_free_module_does_not_load_outcomes():
    code = "import sys; import wp10_hcdg.adapters.source; sys.exit('wp10_hcdg.adapters.outcomes' in sys.modules)"
    assert subprocess.run([sys.executable, "-B", "-c", code], cwd=source.ROOT).returncode == 0


def test_only_named_modules_may_import_outcomes():
    """Runtime code must not reach labels. Later steps add training and evaluation modules here on purpose."""
    allowed = {"outcomes.py", "baselines.py", "eval.py", "train.py"}
    for path in (source.ROOT / "wp10_hcdg").rglob("*.py"):
        names = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                names |= {node.module or ""} | {a.name for a in node.names}
            elif isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
        if any(n.split(".")[-1] == "outcomes" for n in names):
            assert path.name in allowed, f"{path} imports outcomes"
