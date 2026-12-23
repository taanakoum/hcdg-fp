"""Can latent causal representation learning recover hidden wear and load at this sample size? (D-063)

    .venv/Scripts/python.exe -B -m scripts.simulate_latents

Compact versions of LEAP, TDRL, multi-view alignment and the sparsity principle on simulated data only.
Writes docs/hcdg/results/step-09-latents.json.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from scripts.run_heads import RESULTS

SIZES = {"real size": (10, 12), "10,000 runs": (100, 100)}  # trajectories, length
READINGS, HIDDEN, STEPS = 10, 32, 3000


def mixing(rng, inputs, outputs):
    """A random smooth map with orthogonal weights, injective when outputs >= inputs."""
    a = np.linalg.qr(rng.normal(size=(outputs, inputs)))[0]
    b = np.linalg.qr(rng.normal(size=(outputs, outputs)))[0]
    return lambda z: (lambda h: h + 0.5 * np.tanh(1.5 * h))(z @ a.T) @ b.T


def temporal(rng, trajectories, length):
    """Wear and load with lagged effects; every trajectory belongs to one of five regimes with its own noise and pace."""
    regime = np.arange(trajectories) % 5
    pace, noise = np.linspace(0.5, 1.5, 5)[regime], np.linspace(0.3, 1.2, 5)[regime]
    z = np.zeros((trajectories, length, 2))
    z[:, 0] = rng.normal(size=(trajectories, 2))
    for t in range(1, length):
        wear, load = z[:, t - 1].T
        e = rng.laplace(size=(trajectories, 2)) * noise[:, None]
        z[:, t, 0] = 0.8 * wear + 0.6 * pace * np.tanh(load) + 0.5 * e[:, 0]
        z[:, t, 1] = 0.5 * load + 0.4 * np.sin(wear) + 0.7 * e[:, 1]
    z = z / z.reshape(-1, 2).std(0)
    return z, regime


def match(found, truth):
    """Mean absolute rank correlation under the best one-to-one matching of columns."""
    k = truth.shape[1]
    c = np.abs(np.array([[spearmanr(found[:, i], truth[:, j])[0] for j in range(k)] for i in range(found.shape[1])]))
    return float(max(np.mean([c[p[j], j] for j in range(k)]) for p in permutations(range(found.shape[1]), k)))


def components(x, k):
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    return u[:, :k] * s[:k]


def net(a, b):
    return nn.Sequential(nn.Linear(a, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, b))


def sequence(rng, size, dynamics):
    """LEAP (dynamics False: regimes change the noise law) or TDRL (True: regimes also change the transition)."""
    z, regime = temporal(rng, *size)
    x = mixing(rng, 2, READINGS)(z) + 0.02 * rng.normal(size=(*z.shape[:2], READINGS))
    x = (x - x.mean((0, 1))) / x.std((0, 1))
    data, u = torch.tensor(x, dtype=torch.float32), torch.tensor(regime)
    enc, dec = net(READINGS, 4), net(2, READINGS)
    code = nn.Embedding(5, 4)
    inverse = nn.ModuleList(net(3 + (4 if dynamics else 0), 1) for _ in range(2))  # noise from (z_i now, z before)
    law = nn.Embedding(5, 4)  # per regime: shift and log scale of both noises
    nn.init.zeros_(law.weight)
    params = [p for m in (enc, dec, code, inverse, law) for p in m.parameters()]
    opt = torch.optim.Adam(params, lr=2e-3)
    for _ in range(STEPS):
        pick = torch.randint(len(data), (min(len(data), 16),))
        start = int(torch.randint(max(data.shape[1] - 24, 0) + 1, (1,)))
        d, r = data[pick, start:start + 24], u[pick]
        m, s = enc(d).chunk(2, -1)
        s = s.clamp(-6, 2)
        q = m + torch.randn_like(m) * torch.exp(s)
        fit = 0.5 * ((dec(q) - d) ** 2).sum(-1) / 0.05
        entropy = (s + 0.5 * np.log(2 * np.pi * np.e)).sum(-1)
        now, before = q[:, 1:], q[:, :-1]
        shift, scale = law(r)[:, None].chunk(2, -1)
        prior = 0
        for i in range(2):
            parts = [now[..., i:i + 1], before] + ([code(r)[:, None].expand(-1, now.shape[1], -1)] if dynamics else [])
            own = parts[0].detach().requires_grad_(True) if not parts[0].requires_grad else parts[0]
            e = inverse[i](torch.cat([own, *parts[1:]], -1)) + own
            slope = torch.autograd.grad(e.sum(), own, create_graph=True)[0]
            v = (e[..., 0] - shift[..., i]) * torch.exp(-scale[..., i])
            prior = prior - np.sqrt(2) * v.abs() - scale[..., i] + torch.log(slope[..., 0].abs() + 1e-6)
        first = -0.5 * (q[:, 0] ** 2).sum(-1)
        loss = fit.mean() - 0.1 * (entropy.mean() + (prior.sum(-1) + first).mean() / d.shape[1])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    with torch.no_grad():
        found = enc(data)[..., :2].numpy().reshape(-1, 2)
    truth = z.reshape(-1, 2)
    return match(found, truth), match(components(x.reshape(-1, READINGS), 2), truth)


def multiview(rng, size, _):
    """Two views share wear; each has a private cause. Aligned codes should keep wear and drop the private causes."""
    n = size[0] * size[1]
    shared, own = rng.normal(size=(n, 1)), rng.normal(size=(n, 2))
    views = [mixing(rng, 2, 5)(np.column_stack([shared, own[:, [i]]])) for i in range(2)]
    data = [torch.tensor((v - v.mean(0)) / v.std(0), dtype=torch.float32) for v in views]
    encoders = [net(5, 1) for _ in range(2)]
    opt = torch.optim.Adam([p for e in encoders for p in e.parameters()], lr=2e-3)
    for _ in range(STEPS):
        pick = torch.randint(n, (min(n, 256),))
        a, b = (e(d[pick]) for e, d in zip(encoders, data))
        a, b = (v / v.std(0) for v in (a, b))
        sim = -((a - b.T) ** 2) / 0.1
        target = torch.arange(len(pick))
        loss = nn.functional.cross_entropy(sim, target) + nn.functional.cross_entropy(sim.T, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    fresh = rng.permutation(n)
    with torch.no_grad():
        found = encoders[0](data[0]).numpy()[fresh]
    return match(found, shared[fresh]), match(components(views[0], 1), shared)


def sparse(rng, size, _):
    """Each run shows a random subset of three latents (the others rest at zero); codes are pushed to be sparse."""
    n = size[0] * size[1]
    z = rng.normal(size=(n, 3)) * (rng.random((n, 3)) < 0.5)
    x = z @ np.linalg.qr(rng.normal(size=(READINGS, 3)))[0].T  # the principle is proven for linear mixing
    data = torch.tensor(x / x.std(), dtype=torch.float32)
    enc, dec = nn.Linear(READINGS, 3), nn.Linear(3, READINGS)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=2e-3)
    for _ in range(STEPS):
        d = data[torch.randint(n, (min(n, 256),))]
        code = enc(d)
        code = code / code.std(0)
        loss = 50 * ((dec(code) - d) ** 2).mean() + 0.3 * code.abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        found = enc(data).numpy()
    return match(found, z), match(components(x, 3), z)


METHODS = {"LEAP": (sequence, False), "TDRL": (sequence, True), "multi-view alignment": (multiview, None),
           "sparsity principle": (sparse, None)}


def one(job):
    name, size, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    f, arg = METHODS[name]
    return job, f(np.random.default_rng(seed), SIZES[size], arg)


if __name__ == "__main__":
    jobs = [(m, s, k) for m in METHODS for s in SIZES for k in range(3)]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(one, jobs))
    out = {}
    for (m, s, _), (a, b) in rows:
        out.setdefault(m, {}).setdefault(s, []).append(dict(method=a, components=b))
    table = {m: {s: {k: [round(r[k], 3) for r in v] for k in ("method", "components")} for s, v in d.items()} for m, d in out.items()}
    (RESULTS / "step-09-latents.json").write_text(json.dumps(dict(steps=STEPS, seeds=3, recovery=table), indent=1) + "\n",
                                                  encoding="utf-8", newline="\n")
    for m, d in table.items():
        print(m, d)
