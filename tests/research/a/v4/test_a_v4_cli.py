"""The command line of V4 (V4, I.1): the version decides, no option is ignored, and the state never lands in the repository."""

import os
from pathlib import Path

import pytest
from p14_common.contracts import ContractError
from wp12_research import run
from wp12_research.v4 import cli, config, jobs

V4, V31 = "configs/research/a/v4/full.yaml", "configs/research/a/full.yaml"


def test_the_schema_of_the_configuration_chooses_the_command_line(monkeypatch):
    assert run.versioned(["--config", V4, "--stage", "train"]) and run.versioned([f"--config={V4}"]) and not run.versioned(["--config", V31, "--stage", "train"]) and not run.versioned(["--stage", "x"])
    seen = []
    monkeypatch.setattr(cli, "main", lambda argv: seen.append(argv) or 0)
    assert run.main(["--config", V4, "--stage", "status"]) == 0 and seen == [["--config", V4, "--stage", "status"]]


@pytest.mark.parametrize("stage, extra", [("preflight", ["--row", "0"]), ("manifest", ["--device", "cpu"]), ("train", ["--out", "x"]), ("report", ["--threads", "2"]), ("score", ["--require-cuda"]), ("fixture", ["--manifest", "x"])])
def test_an_option_that_a_stage_does_not_use_is_an_error(stage, extra, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    with pytest.raises(ContractError, match="does not use " + extra[0]):
        cli.read_args(["--config", V4, "--stage", stage, *extra])
    assert cli.main(["--config", V4, "--stage", stage, *extra]) == 2 and "does not use" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.read_args(["--config", V4, "--stage", stage, "--unknown"])


def test_the_commands_of_the_specification_are_understood(tmp_path, monkeypatch):
    monkeypatch.delenv("P14_STATE", raising=False)
    for text in (f"--stage preflight --out {tmp_path}/v4", f"--stage fixture --out {tmp_path}/v4", f"--stage manifest --out {tmp_path}/v4", f"--stage train --manifest {tmp_path}/v4/jobs.jsonl --row 0 --device cuda --require-cuda",
                 f"--stage audit --manifest {tmp_path}/v4/jobs.jsonl --row 0"):
        os.environ.pop("P14_STATE", None)
        assert cli.home(cli.read_args(["--config", V4, *text.split()])) == Path(tmp_path).resolve()  # the folder around v4
    os.environ.pop("P14_STATE", None)
    with pytest.raises(ContractError, match="repository"):
        cli.home(cli.read_args(["--config", V4, "--stage", "manifest", "--out", "docs"]))
    os.environ.pop("P14_STATE", None)


def test_the_chain_of_a_row_holds_everything_it_stands_on_once():
    c = config.fixture(config.read(V4))
    w = run.world(c.full["dataset"])
    got = jobs.manifest(c, w.store().digest, "0" * 40, run.splits(jobs.v31_of(c)[0] | dict(dataset=c.full["dataset"])), ("a43", "no_rate_evidence"))
    rows = [*got["tier1"], *got["upstream"]]
    audit = next(r for r in rows if r.stage == "audit" and r.candidate == "a43")
    chain = jobs.chain(rows, audit)
    assert [r.stage for r in chain] == ["physics", "physics", "synthetic", "observation", "proposal", "joint", "audit"] and len({r.run_id for r in chain}) == len(chain)
    with pytest.raises(ContractError, match="none of the lists"):
        jobs.chain(got["tier1"], audit)


def test_small_settings_can_never_be_taken_for_the_real_ones():
    real = config.read(V4)
    small = config.fixture(real)
    assert small.full["dataset"].startswith("synthetic") and all(small.identity(n) != real.identity(n) for n, a in real.arms["arms"].items() if a["version"] == "4")
    assert real.losses["updates"] == 8 and real.full["draws"] == 2048  # the original is untouched
