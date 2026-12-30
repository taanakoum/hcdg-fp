"""Parts of V5 on a GPU that is none (`fixtures/pretend_gpu.py`), with the label `cuda` and in the precision of the campaign. What a real card would refuse is refused here too: tensors, indices and
generators that were left on the CPU, and types that autocast does not bring together. The whole campaign meets a real card in the rehearsal of check.sbatch."""

import importlib.util
import io
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from wp13_evidence import optim, pretrain
from wp13_evidence.v5 import objectives, train

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("pretend_gpu", ROOT / "tests/research/b/fixtures/pretend_gpu.py")
pretend = sys.modules["pretend_gpu"] = importlib.util.module_from_spec(spec)  # by name, or its tensors could not be saved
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
        # what was saved comes back to the card, unless somebody wants it elsewhere
        assert a.new_tensor([1.0]).is_cuda and a.new_tensor([1], dtype=torch.long).dtype == torch.long
        f = io.BytesIO()
        torch.save(dict(net=[a], step=torch.ones(1)), f)
        back = lambda where: (f.seek(0), torch.load(f, map_location=where, weights_only=True))[1]
        assert [back(w)["net"][0].is_cuda for w in (None, "cuda:0", "cpu")] == [True, True, False] and [back(w)["step"].is_cuda for w in (None, "cuda:0", "cpu")] == [False, True, False]
        assert back("cpu")["net"][0].tolist() == [[1.0] * 4] * 3
    assert not torch.cuda.is_available()


def on_the_card(net):
    """Everything that a fit moves to the card is there afterwards, and is a number"""
    return all(p.is_cuda for p in net.parameters()) and all(bool(torch.isfinite(p.detach().cpu()).all()) for p in net.parameters())


def test_a_joint_update_in_the_precision_of_the_campaign(small, table):
    """History, graph, utility, evidence, code of the domain, router, experts, pretext heads: all losses with their gradients under bf16, one update of the optimizer and the validation after it"""
    net = small.net(layers=1, graph=1, experts=2, evidence=True)
    before = {k: v.clone() for k, v in net.named_parameters()}
    with pretend.card() as seen:
        net, heads = net.to("cuda:0"), pretrain.Pretext(train.new_history(net.config, 3)).to("cuda:0")
        result, _ = train.joint(net, small.study, table, optim.Schedule(epochs=1, steps=1, amp="bf16"), 17, (0, 1), device="cuda:0", assets=2, queries=2, pretext=heads)
        assert on_the_card(net) and math.isfinite(result.best)
        moved = {k.split(".")[0] for k, p in net.named_parameters() if not torch.equal(p.detach().cpu(), before[k])}
    assert moved >= {"backbone", "ask", "graph", "utility", "router", "experts", "heads", "domain", "evidence"} and seen["ops"] > 10 ** 3


@pytest.mark.parametrize("more", [dict(decoder_life="flow", wear="flow", law="flow"), dict(decoder_life="grid", history="cde", law="hurdle")], ids=["flows", "grid and equation"])
def test_the_other_laws_in_the_precision_of_the_campaign(small, table, more):
    """Laws of lifetime, wear and gain that only single arms use: their losses, their gradients, and a forecast"""
    net = small.net(layers=1, graph=0, decoder=2, experts=1, domain=False, local=False, routing="experts", **more)
    draws = [(small.study.training[0], [2, 5])]
    with pretend.card():
        net = net.to("cuda:0")
        parts = train.composite(net, small.study, draws, table, (0,), 17, np.random.default_rng(0), 9, "cuda:0")
        n = 0
        for loss in optim.mixed((objectives.total(p, objectives.WEIGHTS, 9) for _, p in parts), torch.device("cuda:0"), True):
            loss.backward()
            n += 1
        assert n == 1 and any(p.grad is not None for k, p in net.named_parameters() if k.startswith("heads"))
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            out = net.eval()(small.pack([2, 5]).to("cuda:0"))
        assert all(v.is_cuda for v in out.params.values())
