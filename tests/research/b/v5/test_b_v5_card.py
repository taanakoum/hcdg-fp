"""The whole campaign on a GPU that is none (`fixtures/pretend_gpu.py`): every fit, forecast and explanation with the label `cuda`, in the precision of the campaign. What a real card would refuse
is refused here too: tensors, indices and generators that were left on the CPU, and types that autocast does not bring together."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from wp13_evidence import run
from wp13_evidence.v5 import audit, jobs

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("pretend_gpu", ROOT / "tests/research/b/fixtures/pretend_gpu.py")
pretend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pretend)
pytestmark = pytest.mark.skipif(not pretend.guarded(), reason="this torch was built for a real card, or its parts have other names")


def test_the_pretended_card_refuses_what_a_real_one_refuses():
    with pretend.card():
        a, d = torch.ones(3, 4, device="cuda:0"), "cuda:0"
        wrong = [lambda: a + torch.ones(3, 4), lambda: torch.cat([a, torch.ones(3, 4)]), lambda: a.masked_fill(torch.ones(3, 4) > 0, 0.0), lambda: torch.ones(3).gather(0, torch.zeros(1, dtype=torch.long, device=d)),
                 lambda: torch.stack([a.sum(), torch.tensor(1.0)]), lambda: torch.randn(3, generator=torch.Generator(), device=d)]
        for f in wrong:
            with pytest.raises(pretend.WrongDevice):
                f()
        with pytest.raises(TypeError, match="Tensor.cpu"):
            a.numpy()
        assert (a * torch.tensor(2.0)).tolist() == [[2.0] * 4] * 3 and a[torch.tensor([0, 2])].is_cuda and a.cpu().numpy().shape == (3, 4)  # what a real one allows
        with torch.autocast("cuda", torch.bfloat16), pytest.raises(RuntimeError, match="[Dd]type|dtype|same"):
            torch.mm(a, a.T).index_put_((torch.tensor([0], device=d),), torch.ones(1, 3, device=d))
    assert not torch.cuda.is_available()


@pytest.mark.parametrize("arms", ["v5,v4,v3", "v5-large,v5-dense,field", "v5-cde,v5-latent,v5-flow,v5-life-flow"])
def test_the_campaign_runs_on_the_card_in_its_own_precision(arms, tmp_path, monkeypatch, capsys):
    whole = jobs.Job.run_audit

    def looked(self):
        """The audit judges gradients, and those of the pretended card are made up: only its way through the network counts"""
        try:
            return whole(self)
        except FloatingPointError:
            return dict(problems=0)
    monkeypatch.setattr(jobs.Job, "run_audit", looked)
    monkeypatch.setattr(audit, "reproduce", lambda *a, **k: (True, {}))
    with pretend.card() as seen:
        run.main(["--config", str(ROOT / "configs/research/b/v5/full.yaml"), "--stage", "fixture", "--out", str(tmp_path), "--arms", arms, "--device", "cuda:0", "--require-cuda", "--threads", "2"])
    assert seen["ops"] > 10 ** 5
    states = [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("*/*/*/status.json")]
    on = [s for s in states if s["stage"] not in ("labels", "seal", "score", "between")]
    assert len(on) > 20 and all(s["status"] == "SUCCEEDED" and s["device"] == "cuda:0" for s in on)
