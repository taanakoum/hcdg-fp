"""Measuring the worn band in a photo of the cutting edge (D-121).

    p[row, column] = sigmoid(token . w + b)                 is this piece of the edge worn?
    height[column] = sum over rows of p                     in tokens; does not depend on where the edge lies
    reading        = um per token x soft maximum of height  one constant per camera

Only the graded wear of whole photos is needed, no outline. w and b say how worn metal looks, the constant how large it
is: a new camera needs the constant, not new weights.
"""

from dataclasses import dataclass

import numpy as np

COMPONENTS = 48  # of the tokens, fitted on the training photos
TOKENS_PER_PHOTO = 60  # that define them
SHARPNESS = 1.0  # of the soft maximum, in tokens
STEPS = 300


@dataclass(frozen=True)
class Band:
    mean: np.ndarray
    basis: np.ndarray
    w: np.ndarray
    b: float
    um_per_token: dict  # {camera: constant}

    def worn(self, tokens):
        """[photo, row, column] probability of being worn."""
        z = ((tokens.astype(np.float32) - self.mean) @ self.basis) @ self.w + self.b
        return 1 / (1 + np.exp(-z))

    def height(self, tokens):
        return soft_maximum(self.worn(tokens))

    def read(self, tokens, camera):
        """Band height in um."""
        return self.um_per_token[camera] * self.height(tokens)


def soft_maximum(p):
    """Height of the band in tokens: the highest column, softened so that one odd column does not decide."""
    h = p.sum(axis=-2)
    h = (h[..., :-2] + h[..., 1:-1] + h[..., 2:]) / 3
    q = np.exp((h - h.max(axis=-1, keepdims=True)) / SHARPNESS)
    return (q * h).sum(axis=-1) / q.sum(axis=-1)


def weights(tools):
    """Every tool weighs one."""
    _, i, n = np.unique(tools, return_inverse=True, return_counts=True)
    return 1 / n[i]


def compress(tokens, seed=0):
    """Mean and whitened principal axes of the tokens of the training photos."""
    rng, (n, r, c, d) = np.random.default_rng(seed), tokens.shape
    pick = rng.integers(r * c, size=(n, TOKENS_PER_PHOTO))
    x = np.concatenate([tokens[i].reshape(r * c, d)[pick[i]] for i in range(n)]).astype(np.float64)
    mean = x.mean(axis=0)
    value, vector = np.linalg.eigh(np.cov((x - mean).T))
    keep = np.argsort(value)[::-1][:COMPONENTS]
    return mean.astype(np.float32), (vector[:, keep] / np.sqrt(value[keep])).astype(np.float32)


def project(tokens, mean, basis, block=64):
    """Compressed tokens, read in blocks so that the file never has to fit in memory."""
    return np.concatenate([(np.asarray(tokens[i:i + block], np.float32) - mean) @ basis for i in range(0, len(tokens), block)])


def fit(tokens, wear, tools, cameras, penalty=0.03, seed=0):
    """tokens: [photo, row, column, 384] of the training photos (one shape), wear in um."""
    import torch
    torch.manual_seed(seed)
    mean, basis = compress(tokens, seed)
    x = torch.from_numpy(project(tokens, mean, basis))
    y, v = torch.from_numpy(np.log(wear).astype(np.float32)), torch.from_numpy(weights(tools).astype(np.float32))
    names = sorted(set(cameras))
    camera = torch.tensor([names.index(c) for c in cameras])
    w, b = torch.zeros(x.shape[-1], requires_grad=True), torch.tensor(-2.0, requires_grad=True)
    scale = torch.full((len(names),), float(np.log(24.0)), requires_grad=True)
    with torch.no_grad():
        w += 0.01 * torch.randn(len(w))
    optimiser = torch.optim.Adam([dict(params=[w, b], lr=0.05), dict(params=[scale], lr=0.02)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, STEPS)
    for _ in range(STEPS):
        optimiser.zero_grad()
        h = torch.sigmoid(x @ w + b).sum(dim=1)
        h = (h[:, :-2] + h[:, 1:-1] + h[:, 2:]) / 3
        h = (torch.softmax(h / SHARPNESS, dim=1) * h).sum(dim=1)
        error = torch.log(h + 1e-3) + scale[camera] - y
        loss = (v * torch.nn.functional.huber_loss(error, torch.zeros_like(error), reduction="none", delta=0.3)).sum() / v.sum() + penalty * (w ** 2).mean()
        loss.backward()
        optimiser.step()
        schedule.step()
    w = w.detach().numpy()
    return Band(mean, basis, w, float(b), {n: float(np.exp(s)) for n, s in zip(names, scale.detach().numpy())})


def constant(height, wear, tools):
    """um per token of a new camera from labelled tools, every tool weighing one."""
    return float(np.exp(np.average(np.log(wear) - np.log(height), weights=weights(tools))))
