"""Small observation heads: ridge regression of log wear on standardised features (handbook I.4, I.6).

A head returns a wear proxy in micrometres. It is not a likelihood until calibration.py has seen its errors on tools
it was not fitted on.
"""

from dataclasses import dataclass, replace

import numpy as np

ALPHAS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
CLIP = (5.0, 250.0)  # um; proxies outside the graded range carry no more information


@dataclass(frozen=True)
class Spec:
    """sources: ((name, principal components or 0 for all columns), ...). difference: weight of same-unit pairs."""
    name: str
    sources: tuple
    difference: float = 0.0
    structure: str = "single"  # calibration.STRUCTURES
    discount: bool = True  # False: treat consecutive errors as independent (ablation)
    nu: float = 5.0  # degrees of freedom of the error law; a large value is Gaussian
    swap: bool = False  # control: evidence comes from another tool at the same exposure
    dropout: bool = False  # train with removed and corrupted sources as well (I.8, D-036)
    masked: tuple = ()  # photo modalities this copy of the head has to do without
    model: str = "ridge"  # or "network", "adapter"
    seed: int = 0
    limit: float = 110.0  # wear limit that defines total life, for life evidence only


def weights(tools):
    """Every tool counts the same."""
    names, inverse, n = np.unique(tools, return_inverse=True, return_counts=True)
    return 1.0 / n[inverse] / len(names)


class Components:
    """Principal components of the fit rows; the sample-space solution, since columns outnumber rows."""

    def __init__(self, x, k):
        x = x[np.isfinite(x).all(axis=1)]  # rows without the photo define nothing
        self.mean = x.mean(axis=0)
        q = x - self.mean
        value, vector = np.linalg.eigh(q @ q.T)
        value, vector = value[::-1][:k], vector[:, ::-1][:, :k]
        self.basis = q.T @ (vector / np.sqrt(np.maximum(value, 1e-9)))

    def __call__(self, x):
        return np.nan_to_num(x - self.mean, nan=0.0) @ self.basis  # a removed photo counts as the average one


class Inputs:
    """Standardised columns of all sources, fitted on the fit rows."""

    def __init__(self, blocks, spec, w, natural=None):
        """natural: number of leading rows that are no augmented copies; only those define the components."""
        self.parts = [Components(x[:natural], k) if k else None for x, (_, k) in zip(blocks, spec.sources)]
        x = self._join(blocks)
        self.mean = np.nansum(w[:, None] * x, axis=0) / np.maximum((w[:, None] * np.isfinite(x)).sum(axis=0), 1e-300)
        sd = np.sqrt(np.nansum(w[:, None] * (x - self.mean) ** 2, axis=0))
        self.scale = np.where(sd > 1e-9, 1 / np.maximum(sd, 1e-9), 0.0)  # constant columns are dropped

    def _join(self, blocks):
        return np.concatenate([p(b) if p else np.concatenate([b, np.isfinite(b)], axis=1)
                               for p, b in zip(self.parts, blocks)], axis=1)

    def __call__(self, blocks):
        return np.nan_to_num((self._join(blocks) - self.mean) * self.scale, nan=0.0)


class Ridge:
    """Fitted for every penalty at once. Missing values count as average and are flagged by a mask column."""

    def __init__(self, blocks, spec, y, tools, pairs=None, share=None, natural=None):
        """share: relative weight of each row, for augmented copies. natural: number of rows before those copies."""
        w = weights(tools) if share is None else share / share.sum()
        self.inputs = Inputs(blocks, spec, w, natural)
        z, t = self.inputs(blocks), np.log(y)
        self.level = w @ t
        gram, cross = (z * w[:, None]).T @ z, (z * w[:, None]).T @ (t - self.level)
        self.spread = gram.copy()
        if spec.difference and pairs is not None and len(pairs):
            i, j = pairs.T
            v = weights(tools[i])[:, None] * spec.difference
            gram += ((z[j] - z[i]) * v).T @ (z[j] - z[i])
            cross += ((z[j] - z[i]) * v).T @ (t[j] - t[i])
        self.beta = {a: np.linalg.solve(gram + a * np.eye(len(gram)), cross) for a in ALPHAS}

    def predict(self, blocks, alpha):
        return np.clip(np.exp(self.inputs(blocks) @ self.beta[alpha] + self.level), *CLIP)

    def distance(self, blocks, alpha):
        """Leverage of each row: how far its inputs lie from the training rows."""
        z = self.inputs(blocks)
        return (z * np.linalg.solve(self.spread + alpha * np.eye(len(self.spread)), z.T).T).sum(axis=1)


STEPS = (25, 50, 100, 200, 400)  # training lengths of the neural heads; chosen like a ridge penalty


class Network:
    """Neural heads with the interface of Ridge: Student-t regression of log wear, one state kept per training length.

    "network": one hidden layer of 32 on the ridge's inputs. "adapter" (I.7 A): the 9 tokens of each photo, projected
    to width 32 with type and position embeddings, pooled by two learned queries, joined with the other inputs.
    """

    def __init__(self, blocks, spec, y, tools, pairs=None, share=None, natural=None):
        import torch
        torch.manual_seed(spec.seed)
        torch.set_num_threads(1)
        w = weights(tools) if share is None else share / share.sum()
        self.tokens = [i for i, (_, k) in enumerate(spec.sources) if k and spec.model == "adapter"]
        flat = [i for i in range(len(blocks)) if i not in self.tokens]
        self.flat = flat
        self.inputs = Inputs([blocks[i] for i in flat], replace(spec, sources=tuple(spec.sources[i] for i in flat)), w)
        self.token_mean = [np.nanmean(blocks[i], axis=0) for i in self.tokens]
        self.token_sd = [float(np.nanstd(blocks[i] - m)) for i, m in zip(self.tokens, self.token_mean)]
        t = np.log(y)
        self.level, self.spread = float(w @ t), float(np.sqrt(w @ (t - w @ t) ** 2))
        x = self._tensors(blocks)
        target = torch.tensor((t - self.level) / self.spread, dtype=torch.float32)
        w = torch.tensor(w, dtype=torch.float32)
        self.shape = x[0].shape[1], len(self.tokens)
        net = _module(*self.shape)
        optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        if pairs is not None and len(pairs):
            i, j = torch.tensor(pairs.T)
            v = torch.tensor(weights(tools[pairs[:, 0]]) * spec.difference, dtype=torch.float32)
        self.states = {}
        for step in range(1, max(STEPS) + 1):
            mean, log_scale = net(*x)
            e = (target - mean) * torch.exp(-log_scale)
            loss = (w * (log_scale + 3 * torch.log1p(e ** 2 / 5))).sum()
            if spec.difference and pairs is not None and len(pairs):
                d = (mean[j] - mean[i]) - (target[j] - target[i])
                loss = loss + 0.2 * (v * torch.nn.functional.huber_loss(d, torch.zeros_like(d), reduction="none")).sum()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            if step in STEPS:
                self.states[step] = {k: p.detach().clone() for k, p in net.state_dict().items()}
        self.parameters = sum(p.numel() for p in net.parameters())

    def _tensors(self, blocks):
        import torch
        out = [self.inputs([blocks[i] for i in self.flat])]
        out += [np.nan_to_num((blocks[i] - m) / s, nan=0.0).reshape(-1, 9, blocks[i].shape[1] // 9)
                for i, m, s in zip(self.tokens, self.token_mean, self.token_sd)]
        return [torch.tensor(a, dtype=torch.float32) for a in out]

    def predict(self, blocks, steps):
        import torch
        net = _module(*self.shape)
        net.load_state_dict(self.states[steps])
        with torch.no_grad():
            mean = net(*self._tensors(blocks))[0].numpy().astype(float)
        return np.clip(np.exp(mean * self.spread + self.level), *CLIP)


def _module(columns, photos, width=32):
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Linear(384, width) if photos else None
            self.place = nn.Parameter(torch.randn(photos, 9, width) * 0.02)
            self.query = nn.Parameter(torch.randn(photos, 2, width) * 0.02)
            self.body = nn.Sequential(nn.Linear(columns + photos * 2 * width, 32), nn.GELU(), nn.Linear(32, 2))
            nn.init.zeros_(self.body[-1].weight), nn.init.zeros_(self.body[-1].bias)

        def forward(self, x, *tokens):
            parts = [x]
            for i, t in enumerate(tokens):
                h = self.project(t) + self.place[i]
                a = torch.softmax(h @ self.query[i].T / width ** 0.5, dim=1)
                parts.append((a.transpose(1, 2) @ h).flatten(1))
            mean, log_scale = self.body(torch.cat(parts, 1)).unbind(1)
            return mean, log_scale.clamp(-3, 2)
    return Head()


def graph_network(z, y, w, new, seed=0):
    """G_NN: the topology of G2 as a network. Force acts on remaining life only through one load node.

    z: standardised inputs, the first four columns being exposure, its square and their flags. Returns {training
    length: predictions for `new`}.
    """
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    z, new, w = (torch.tensor(a, dtype=torch.float32) for a in (z, new, w))
    level, spread = float(w @ torch.tensor(y, dtype=torch.float32)), float(np.std(y))
    t = torch.tensor((y - level) / spread, dtype=torch.float32)
    load = torch.nn.Sequential(torch.nn.Linear(z.shape[1] - 4, 4), torch.nn.GELU(), torch.nn.Linear(4, 1))
    life = torch.nn.Linear(4, 1)
    opt, out = torch.optim.AdamW([*load.parameters(), *life.parameters()], lr=1e-2, weight_decay=1e-2), {}

    def predict(x):
        a = load(x[:, 4:])
        return life(torch.cat([x[:, :2], a, a * x[:, :1]], 1))[:, 0]
    for step in range(1, max(STEPS) + 1):
        loss = (w * (predict(z) - t) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in STEPS:
            with torch.no_grad():
                out[step] = predict(new).numpy().astype(float) * spread + level
    return out


def augment(blocks, spec, y, tools, columns):
    """Natural rows plus copies with one photo modality removed or with corrupted figures (D-036).

    columns: {modality: [(block, column slice)]}. Returns blocks, y, tools, row shares.
    """
    w, n = weights(tools), len(y)
    rng = np.random.default_rng(spec.seed)
    copies, shares = [blocks], [0.75 * w]
    for m in sorted(columns):
        copies.append(remove(blocks, columns[m]))
        shares.append(0.20 / len(columns) * w)
    noisy = [b.copy() for b in blocks]
    for i, (_, k) in enumerate(spec.sources):
        if not k:  # gain and noise on the figures; photo tokens would need the photo itself corrupted
            sd = np.nanstd(noisy[i], axis=0)
            noisy[i] = noisy[i] * rng.uniform(0.7, 1.3, (n, 1)) + rng.normal(size=noisy[i].shape) * 0.5 * sd
    copies.append(noisy)
    shares.append(0.05 * w)
    return ([np.concatenate(b) for b in zip(*copies)], np.tile(y, len(copies)), np.tile(tools, len(copies)),
            np.concatenate(shares))


def remove(blocks, places):
    out = [b.copy() for b in blocks]
    for i, part in places:
        out[i][:, part] = np.nan
    return out


def same_unit_pairs(tools, units, order, steps=(1, 2)):
    """Index pairs of the same tool and unit that are `steps` observations apart (handbook I.6)."""
    out = []
    for key in sorted({(t, u) for t, u in zip(tools, units) if u is not None}):
        rows = [i for i in np.argsort(order, kind="stable") if (tools[i], units[i]) == key]
        out += [(a, b) for s in steps for a, b in zip(rows, rows[s:])]
    return np.array(out, dtype=int).reshape(-1, 2)
