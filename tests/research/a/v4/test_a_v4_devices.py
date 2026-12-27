"""The same numbers on the processor and on the GPU (V4, IV): in double precision, with the same random numbers, to 1e-7 absolute or 1e-5 relative.

Skipped where there is no GPU; the job check.sbatch runs it on the cluster.
"""

import copy

import pytest
import torch
from v4_kit import model, released, shake
from wp12_research.process import HostNoise
from wp12_research.v4 import config, paths, posterior
from wp12_research.v4 import filter as particles

LIMIT = config.read("configs/research/a/v4/full.yaml").hardware["agreement"]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU here")


def close(a, b, what):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    off = (a - b).abs()
    assert bool((off <= torch.maximum(torch.full_like(a, LIMIT["absolute"]), LIMIT["relative"] * a.abs())).all()), f"{what}: {float(off.max()):.2e} at a size of {float(a.abs().max()):.2e}"


def moved(tl, device):
    import dataclasses
    return dataclasses.replace(tl, **{f.name: v.to(device) for f in dataclasses.fields(tl) if isinstance(v := getattr(tl, f.name), torch.Tensor)})


@pytest.mark.parametrize("law", ["gamma", "flow", "jumps"])
def test_filter_gradients_and_futures_agree(law):
    parts, tl, got = [shake(p, 0.05, i) for i, p in enumerate(model(law))], released(2, 4), {}
    for device in ("cpu", "cuda"):
        mine, t = [copy.deepcopy(p).to(device) for p in parts], moved(tl, device)
        noise = HostNoise(3, device, torch.float64)
        out = particles.Filter(*mine, particles.Settings(particles=32, resample=False, how=posterior.How(path=True))).run(t, noise)
        loss = out.log_z.sum() if out.log_z.requires_grad else torch.stack(out.gains).sum()
        grads = torch.autograd.grad(loss, [p for p in mine[0].parameters()], allow_unused=True)
        with torch.no_grad():
            u = paths.rollout(mine[0], out.last.x.detach(), mine[0].context(t.C[:, -1]), t.s[:, -1:], [0.1, 0.2], noise.at(use="life"), (110.0,))
        got[device] = dict(wear=out.last.x.W, z=out.last.x.z, m=out.last.x.m, weights=out.last.logw, normaliser=out.log_z, future=u.wear), grads
    for k, v in got["cpu"][0].items():
        close(v, got["cuda"][0][k], k)
    for n, a, b in zip([n for n, _ in parts[0].named_parameters()], got["cpu"][1], got["cuda"][1]):
        assert (a is None) == (b is None), n
        if a is not None:
            close(a, b, f"gradient of {n}")


def test_the_step_of_the_gpu_is_float64_where_wear_is_kept():
    parts = [p.to("cuda") for p in model("jumps", double=False)]
    out = particles.Filter(*parts, particles.Settings(particles=16)).run(moved(released(1, 3, dtype=torch.float32), "cuda"), HostNoise(1, "cuda", torch.float32))
    assert out.last.x.W.dtype == torch.float64 and out.last.x.z.dtype == torch.float32 and out.last.logw.dtype == torch.float64
