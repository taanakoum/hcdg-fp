"""Measuring the worn band in a photo of the cutting edge (D-121, D-123). Two readings with opposite strengths:

`own_flank` and `band_height`: a piece of the edge is worn if it no longer looks like this tool's own unworn flank, taken
from its first photos below any wear. The band is what is worn without a gap from the edge downwards. No wear label is used;
two numbers per camera turn a height in tokens into um. It follows the wear of a tool well, but a tool's level less so.

`fit`: a layer learned from the graded wear of whole photos, no outline needed. It gives the level, but a coarser course:

    p[row, column] = sigmoid(token . w + b)                 is this piece of the edge worn?
    height[column] = sum over rows of p                     in tokens; does not depend on where the edge lies
    reading        = um per token x soft maximum of height  one constant per camera

`together` takes their mean in log wear and lets wear only grow. A new camera needs the constants, not new weights.
"""

from dataclasses import dataclass

import numpy as np

REFERENCE = (7.0, 17.5)  # tokens below the edge: unworn flank in the first photos
BANK, NEAREST = 300, 5  # reference tokens kept per tool, and how many of them a token is compared with
THRESHOLD, STEEPNESS = 0.2, 40.0  # cosine distance from the own flank that counts as worn
BRIDGE = 1.3  # a token slightly below the threshold does not end the band
SKIP = 8 / 42  # share of the columns on the left, beside the cut
HIGHEST = 10 / 34  # share of the remaining columns that decide
OFFSET = 0.6  # tokens; keeps the logarithm finite for very small bands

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


def edge_line(gray):
    """Edge as (row at the left border, slope), both as a share of the height: the straight line with the strongest step from dark
    (background) to bright (tool) going down. gray: [height, width] with the edge on top. A line, because chips hide parts of it."""
    n, m = gray.shape
    k, w = max(m // 50, 1), max(n // 28, 2)
    columns = gray[:, :m // k * k].reshape(n, -1, k).mean(axis=2)
    total = np.cumsum(np.vstack([np.zeros(columns.shape[1]), columns]), axis=0)
    y = np.arange(w, n - w)
    step = np.log((total[y + w] - total[y]) / w + 4) - np.log((total[y] - total[y - w]) / w + 4)
    x = (np.arange(columns.shape[1]) + 0.5) * k / m
    use, best = np.flatnonzero(x > 0.25), (-np.inf, 0.0, 0.0)
    starts = np.arange(0.15, 0.6, 0.005)
    for slope in np.arange(-0.06, 0.31, 0.015):  # of the height over the whole width
        line = starts[:, None] + slope * x[use]
        i = np.round(line * n).astype(int) - w
        ok = (i >= 0) & (i < len(y))
        v = np.where(ok, np.clip(step[i.clip(0, len(y) - 1), use], -1, 1.2), -1).mean(axis=1)
        if v.max() > best[0]:
            best = (v.max(), starts[v.argmax()], slope)
    return best[1:]


def depth(line, rows, columns):
    """Tokens below the edge at the centre of every token, [row, column]."""
    return (np.arange(rows) + 0.5)[:, None] - rows * (line[0] + line[1] * (np.arange(columns) + 0.5) / columns)[None]


def own_flank(first, depths, seed=0):
    """Reference of one tool from its first photos. first: [photo, row, column, 384]."""
    columns = np.arange(first.shape[2]) >= SKIP * first.shape[2]
    ok = (depths > REFERENCE[0]) & (depths < REFERENCE[1]) & columns
    x = first[ok].astype(np.float32)
    x = x[np.random.default_rng(seed).permutation(len(x))[:BANK]]
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def band_height(tokens, depths, bank):
    """Height in tokens of the band that is worn without a gap from the edge downwards. One photo, [row, column, 384]."""
    x = tokens.astype(np.float32)
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    distance = 1 - np.sort(x @ bank.T, axis=-1)[..., -NEAREST:].mean(axis=-1)
    p = 1 / (1 + np.exp(-(distance - THRESHOLD) * STEEPNESS))
    p[:, 1:-1] = (p[:, :-2] + p[:, 1:-1] + p[:, 2:]) / 3
    below = depths >= 0
    run = np.cumprod(np.where(below, np.clip(BRIDGE * p, 0, 1), 1), axis=0) * below
    h = np.sort(run.sum(axis=0)[int(np.ceil(SKIP * p.shape[1])):])
    return float(h[-max(int(round(HIGHEST * len(h))), 1):].mean())


def only_grows(values):
    """At every pass the end of the best non-decreasing curve through the readings so far; later readings change nothing before them."""
    total = np.concatenate([[0.0], np.cumsum(values)])
    return np.array([((total[t + 1] - total[:t + 1]) / np.arange(t + 1, 0, -1)).max() for t in range(len(values))])


def together(measured, learned, tool, order):
    """Log wear from both readings for the photos of all tools; NaN where there is no reading. measured alone may be missing."""
    v = np.where(np.isfinite(measured), (measured + learned) / 2, learned)
    out = np.full(len(v), np.nan)
    for t in np.unique(tool):
        i = np.flatnonzero((tool == t) & np.isfinite(v))
        i = i[np.argsort(order[i], kind="stable")]
        out[i] = only_grows(v[i])
    return out


def calibrate(height, wear, tools):
    """(level, slope) of log wear on log(height + OFFSET) from labelled tools, every tool weighing one; the slope is held near one."""
    x, y, w = np.log(np.asarray(height) + OFFSET), np.log(wear), weights(tools)
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    slope = ((w * (x - mx) * (y - my)).sum() + 0.05) / ((w * (x - mx) ** 2).sum() + 0.05)
    return float(my - slope * mx), float(slope)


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
