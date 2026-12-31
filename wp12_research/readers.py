"""From frozen tokens to raw proxies, on training tools only (V3.1, 3.2 and stage 1 of 4.2).

Two readers share one interface, reader(events, tokens) -> (raw [E, 4], vector [E, D]):
    RidgeReader    closed form; the compact control and the source of the cross-fitted damage behind the change baseline
    NeuralReader   the event encoder with its heads, after self-supervision
Predictions for training tools always come from models that have not seen the tool.

Residual changes are predicted relative to the mean of the tools that a model is fitted on. With that mean left in, a reading without any
content is low exactly for the tools that wear fast, because their absence lowers the mean (tests/research/a/test_a_readers.py).
"""

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from . import encoders as en
from . import matches
from .conditional_innovations import log_t, submatrix_cholesky
from .observations import _equal
from .process import clipped


@dataclass
class Rows:
    """Every reading of the training tools with its targets, in one order. Label side: never leaves the training code."""
    ids: list
    src: np.ndarray  # [n]
    tool: np.ndarray  # [n] index of the tool
    position: np.ndarray  # [n] pass at which the reading was made
    s: np.ndarray  # [n] ks
    meta: np.ndarray  # [n, 16] scaled
    level: np.ndarray  # [n] um, nan where the pass has no reading of the wear
    change: np.ndarray  # [n, 3] um, later reading minus this one
    gap: np.ndarray  # [n, 3] ks
    block: np.ndarray  # [n], -1 unknown
    phase: np.ndarray  # [n] third of the training exposures
    sigma: float  # scale of a wear reading, um
    residual: np.ndarray = None  # [n, 3] change beyond the baseline of present damage and exposure

    def take(self, i):
        f = lambda v: v[i] if isinstance(v, np.ndarray) else v
        return Rows([self.ids[k] for k in np.arange(len(self.ids))[i]], *(f(getattr(self, k)) for k in ("src", "tool", "position", "s", "meta", "level", "change", "gap", "block", "phase", "sigma", "residual")))


def scales(rows, use):
    """(centre and spread of the wear, width [3] and mean [3] of the residual changes) of the rows `use`; every tool has equal weight."""
    tool, ok = rows.tool[use], np.isfinite(rows.level[use])
    w, y = _equal(tool), rows.level[use]
    c = np.average(y[ok], weights=w[ok])
    spread = np.sqrt(np.average((y[ok] - c) ** 2, weights=w[ok]))
    if rows.residual is None:
        return float(c), float(spread), np.ones(3), np.zeros(3)
    r = rows.residual[use]
    base = [np.average(r[m, j], weights=_equal(tool[m])) if m.any() else 0.0 for j in range(3) for m in [np.isfinite(r[:, j])]]
    return float(c), float(spread), np.array([max(1.0, np.nanstd(r[:, j])) if np.isfinite(r[:, j]).any() else 1.0 for j in range(3)]), np.array(base)


# ridge

def flat(tokens):
    """Fixed summary of one reading: mean token, spread over the tokens, and the figures in physical units."""
    x, ok = np.asarray(tokens["tokens"], np.float32), np.asarray(tokens["valid"], bool)
    x = x[ok] if ok.any() else np.zeros((1, x.shape[1]), np.float32)
    out = [x.mean(0), x.std(0)]
    if "series" in tokens:
        out.append(np.nan_to_num(np.asarray(tokens["series"], np.float32)))
    if "numbers" in tokens:
        out.append(np.asarray(tokens["numbers"], np.float32)[:, 0])
    return np.concatenate(out)


class Ridge:
    """Several targets on the same standardised inputs; the penalty is chosen on training tools that are left out."""
    ALPHAS = tuple(np.geomspace(1e-3, 1e2, 11))

    def fit(self, X, Y, tool, min_tools=3):
        self.mean, self.sd = X.mean(0), np.maximum(X.std(0), 1e-6)
        Z = (X - self.mean) / self.sd / math.sqrt(X.shape[1])
        self.weights, self.center, self.alpha = np.zeros((X.shape[1], Y.shape[1])), np.zeros(Y.shape[1]), np.full(Y.shape[1], np.nan)
        for j in range(Y.shape[1]):
            ok = np.isfinite(Y[:, j])
            if ok.sum() < 8 or len(np.unique(tool[ok])) < min_tools:
                continue
            z, y, t = Z[ok], Y[ok, j], tool[ok]
            K, loss, names = z @ z.T, np.zeros(len(self.ALPHAS)), np.unique(t)
            for out in np.array_split(names, min(4, len(names))):  # whole tools are left out, two at a time where there are eight
                a, b = ~np.isin(t, out), np.isin(t, out)
                w = _equal(t[a]) * a.sum()
                c, r = np.average(y[a], weights=w), np.sqrt(w)
                value, vec = np.linalg.eigh(K[np.ix_(a, a)] * r[:, None] * r[None])
                half, goal = (K[np.ix_(b, a)] * r) @ vec, vec.T @ (r * (y[a] - c))
                fold = 1 / np.bincount(np.searchsorted(names, t[b]), minlength=len(names))[np.searchsorted(names, t[b])]
                for i, alpha in enumerate(self.ALPHAS):
                    loss[i] += fold @ (half @ (goal / (np.maximum(value, 0) + alpha)) + c - y[b]) ** 2
            self.alpha[j] = self.ALPHAS[int(np.argmin(loss))]
            w = _equal(t) * len(t)
            self.center[j] = np.average(y, weights=w)
            self.weights[:, j] = z.T @ np.linalg.solve(K + self.alpha[j] * np.diag(1 / w), y - self.center[j])
        return self

    def __call__(self, X):
        out = (X - self.mean) / self.sd / math.sqrt(X.shape[1]) @ self.weights + self.center
        return np.where(np.isfinite(self.alpha), out, np.nan)


def look(item, words=True, how="tokens"):
    """What a reader is shown of one reading. how: "tokens" of the frozen encoders, "described" for plain measurements without any network
    (geometric band, physical signal bands, colours) or "raw" for the recording itself. words False: of a sentence only its numbers."""
    if "numbers" in item:
        return item if words else dict(item, valid=np.zeros_like(item["valid"]))
    if how == "described":
        return dict(tokens=np.nan_to_num(np.asarray(item["described"], np.float32))[None], valid=np.ones(1, bool))
    return item if how == "tokens" else dict(tokens=item["raw"], valid=item["raw_valid"])


class Seen:
    """A feature store through `look`."""

    def __init__(self, store, words=True, how="tokens"):
        self.store, self.words, self.how, self.digest = store, words, how, getattr(store, "digest", "")

    def __getitem__(self, i):
        return look(self.store[i], self.words, self.how)

    def __contains__(self, i):
        return i in self.store

    def widths(self):
        return self.store.widths()


@dataclass
class RidgeReader:
    sources: tuple
    models: dict = field(default_factory=dict)
    shown: tuple = (True, "tokens")  # see `look`

    def fit(self, rows, X, min_tools=3):
        """X: {source index: (row numbers, features)}."""
        for k, (i, x) in X.items():
            Y = np.column_stack([rows.level[i], np.full((len(i), 3), np.nan) if rows.residual is None else rows.residual[i]])
            self.models[k] = Ridge().fit(x, Y, rows.tool[i], min_tools)
            self.models[k].center[1:] = 0.0
        return self

    def predict(self, X, n):
        raw = np.full((n, 4), np.nan)
        for k, (i, x) in X.items():
            if k in self.models and len(i):
                raw[i] = self.models[k](x)
        return raw

    def __call__(self, events, tokens):
        tokens = tokens if self.shown == (True, "tokens") else {i: look(v, *self.shown) for i, v in tokens.items()}
        X = {k: (i, np.stack([flat(tokens[events.ids[j]]) for j in i])) for k in np.unique(events.src) for i in [np.flatnonzero(events.src == k)]}
        return self.predict(X, len(events.ids)), np.zeros((len(events.ids), 0), np.float32)


def crossfit(rows, X, groups, sources, min_tools=3):
    """Out-of-tool predictions of a ridge reader and the reader fitted on all. groups: list of lists of tool indices."""
    raw = np.full((len(rows.ids), 4), np.nan)
    for g in groups:
        a, b = ~np.isin(rows.tool, g), np.isin(rows.tool, g)
        cut = lambda keep: {k: (i[keep[i]], x[keep[i]]) for k, (i, x) in X.items()}
        raw[b] = RidgeReader(sources).fit(rows, cut(a), min_tools).predict(cut(b), len(rows.ids))[b]
    return raw, RidgeReader(sources).fit(rows, X)


def damage_estimate(rows, raw):
    """One out-of-tool damage estimate per reading: the mean over the sources of its pass, weighted by their out-of-tool precision."""
    precision = {}
    for k in np.unique(rows.src):
        i = (rows.src == k) & np.isfinite(raw[:, 0]) & np.isfinite(rows.level)
        precision[k] = 1 / np.average((raw[i, 0] - rows.level[i]) ** 2, weights=_equal(rows.tool[i])) if i.sum() > 5 else 0.0
    w = np.array([precision[k] for k in rows.src]) * np.isfinite(raw[:, 0])
    key = rows.tool * 100000 + rows.position
    _, i = np.unique(key, return_inverse=True)
    top = np.bincount(i, w)
    return np.where(top[i] > 0, np.bincount(i, w * np.nan_to_num(raw[:, 0]))[i] / np.maximum(top[i], 1e-12), np.nan)


# neural

class Tensors:
    """Token batches of the training rows, source by source."""

    def __init__(self, rows, store, sources, device):
        self.rows, self.store, self.sources, self.device = rows, store, sources, device
        self.at, self.kept, self.slot = {}, {}, np.zeros(len(rows.ids), int)
        for k in np.unique(rows.src):  # everything once on the device, tokens in half precision
            i = np.flatnonzero(rows.src == k)
            items = [store[rows.ids[j]] for j in i]
            self.slot[i] = np.arange(len(i))
            put = lambda name, t: torch.as_tensor(np.stack([v[name] for v in items]).astype(t), device=device)
            self.kept[k] = (put("tokens", np.float16), put("valid", bool), torch.as_tensor(rows.meta[i], dtype=torch.float32, device=device),
                            put("numbers", np.float32) if "numbers" in items[0] else None)
        for i, (k, t, p) in enumerate(zip(rows.src, rows.tool, rows.position)):
            self.at.setdefault((int(t), int(p)), []).append(i)
        self.following = {(int(t), int(k), int(p)): i for i, (t, k, p) in enumerate(zip(rows.tool, rows.src, rows.position))}

    def batch(self, index):
        """{source: (row numbers, tokens, valid, meta, numbers)} of the given rows."""
        out = {}
        for k in np.unique(self.rows.src[index]):
            i = index[self.rows.src[index] == k]
            x, ok, meta, num = (None if v is None else v[torch.as_tensor(self.slot[i], device=self.device)] for v in self.kept[k])
            out[self.sources.names[k]] = (i, x.float(), ok, meta, num)
        return out

    def landmarks(self, tools, rng, per_batch=4, passes=8):
        """Batches of 4 tools x 8 passes until every pass of the given tools has been drawn about once."""
        by = {t: [p for (a, p) in self.at if a == t] for t in tools}
        n = max(1, round(sum(map(len, by.values())) / (per_batch * passes)))
        for _ in range(n):
            pick = rng.choice(tools, min(per_batch, len(tools)), replace=False)
            yield np.array(sorted(i for t in pick for p in rng.choice(by[t], min(passes, len(by[t])), replace=False) for i in self.at[(t, p)]))


@dataclass
class NeuralSettings:
    pretrain_epochs: int = 60  # at most
    stop: bool = True  # self-supervision ends where it was best for two tools left out
    epochs: int = 60
    warmup: int = 5
    patience: int = 10
    lr: float = 3e-4
    weight_decay: float = 1e-3
    clip: float = 1.0
    align: str = "conditional"  # or "unconditional", "off"
    align_weight: float = 0.1
    rate: bool = True  # train the progression head
    rank_weight: float = 0.1
    nuisance_weight: float = 0.01
    proxy_weight: float = 0.5  # weight of the change density beside the level density
    tolerance: float = 10.0
    match_error: float = 0.0  # error of a wear reading when two are matched, in units of the estimated one; 0: the reading as it is
    band: float = 1.0  # ks by which the ages of two matched readings may differ where their later progression is compared; 0: any
    corruption: float = 0.05
    pairs: bool = True  # self-supervision also matches the views of one pass; False: every source learns from itself alone


def _lr(k, total, warmup):
    return (k + 1) / warmup if k < warmup else 0.5 * (1 + math.cos(math.pi * (k - warmup) / max(1, total - warmup)))


def pretext(encoder, teacher, data, index, s, rng):
    """[masked, matching, next] of one batch: guessed hidden tokens, the views of one pass, the next pass of the same source (1.3). A term
    without support is None."""
    masked, shared, nxt = [], {}, []
    for name, (i, x, ok, meta, num) in data.batch(index).items():
        kind = encoder.kinds[name]
        side = math.isqrt(ok.shape[1])
        hidden = en.hide_blocks(kind, ok, rng, (side, side) if kind == "image" else None)
        gone = torch.as_tensor(rng.random(len(i)) < 0.2, device=ok.device)  # the whole reading is hidden
        masked.append(en.masked_loss(encoder, teacher, name, x, ok, meta, num, torch.where(gone[:, None], ok, hidden)))
        full = ok if num is None else torch.cat([ok, num.abs().sum(-1) > 0], 1)
        v = encoder.vector(name, encoder.project(name, x, num), full, meta)
        shared[name] = (i, v)
        k = data.sources.index(name)
        j = np.array([data.following.get((int(data.rows.tool[a]), k, int(data.rows.position[a]) + 1), -1) for a in i])
        have = np.flatnonzero(j >= 0)
        if len(have):
            with torch.no_grad():
                _, x2, ok2, m2, n2 = data.batch(j[have])[name]
                goal = teacher.net.vector(name, teacher.net.project(name, x2, n2), ok2 if n2 is None else torch.cat([ok2, n2.abs().sum(-1) > 0], 1), m2)[:, :en.SHARED]
            nxt.append(F.mse_loss(encoder.next(v[have]), F.layer_norm(goal, goal.shape[-1:], eps=1e-12)))  # normalised: a teacher that shrinks makes nothing easier
    pairs, names = [], list(shared)
    place = lambda n: {(int(data.rows.tool[a]), int(data.rows.position[a])): r for r, a in enumerate(shared[n][0])}
    for a in range(len(names) if s.pairs else 0):
        for b in range(a + 1, len(names)):
            if encoder.kinds[names[a]] == encoder.kinds[names[b]] == "text":
                continue
            pa, pb = place(names[a]), place(names[b])
            both = sorted(set(pa) & set(pb))
            if len(both) > 1:
                pairs.append(en.pair_loss(shared[names[a]][1][[pa[c] for c in both], :en.SHARED], shared[names[b]][1][[pb[c] for c in both], :en.SHARED]))
    return [torch.stack(v).mean() if v else None for v in (masked, pairs, nxt)]


def pretrain(encoder, data, tools, s, rng, held=(), epochs=None):
    """Self-supervision on `tools`. Uses no label. Returns (loss per epoch, the same on the tools `held`, number of steps, what each pretext is divided by).

    held: tools that say when to stop, always with the same batches and the same hidden parts. epochs: train exactly so long."""
    teacher, opt = en.Teacher(encoder), torch.optim.AdamW(encoder.parameters(), lr=s.lr, weight_decay=s.weight_decay)
    history, watch, steps = [], [], 0
    before = rng.spawn(1)[0]
    with torch.no_grad():  # as in `supervised`: what each pretext is divided by is fixed before the first update
        first = sizes([{j: v for j, v in enumerate(pretext(encoder, teacher, data, i, s, before)) if v is not None} for i in data.landmarks(tools, before)])
    value = lambda parts: [float("nan") if v is None else float(v.detach()) for v in parts]
    for e in range(epochs or s.pretrain_epochs):
        for g in opt.param_groups:
            g["lr"] = s.lr * _lr(e, s.pretrain_epochs, s.warmup)
        total = []
        for index in data.landmarks(tools, rng):
            parts = pretext(encoder, teacher, data, index, s, rng)
            terms = [w * v / first.setdefault(j, max(float(v.detach()), 1e-4)) for j, (w, v) in enumerate(zip((1.0, 0.5, 0.5), parts)) if v is not None]
            if not terms:
                continue
            opt.zero_grad()
            sum(terms).backward()
            clipped(encoder.parameters(), s.clip, "reader")
            opt.step()
            teacher.follow(encoder)
            steps += 1
            total.append(value(parts))
        history.append(np.nanmean(np.array(total), axis=0).round(4).tolist())
        if len(held):
            same = np.random.default_rng(12)
            with torch.no_grad():
                v = np.nanmean([value(pretext(encoder, teacher, data, index, s, same)) for index in data.landmarks(np.asarray(held), same, passes=16)], axis=0)
            watch.append([*v.round(4).tolist(), round(float(np.nansum([w * a / (f or 1.0) for w, a, f in zip((1.0, 0.5, 0.5), v, map(first.get, range(3)))])), 5)])
            if epochs is None and s.stop and e - int(np.argmin([r[-1] for r in watch])) >= s.patience:
                break
    return history, watch, steps, first


class Losses:
    """The supervised terms on one batch. center, spread: level scale; width, base: scale and mean of the residual changes (see `scales`)."""

    def __init__(self, rows, s, center, spread, width, device, base):
        self.rows, self.s, self.center, self.spread, self.width, self.device = rows, s, center, spread, width, device
        t = lambda v, d=torch.float32: torch.as_tensor(np.nan_to_num(v), dtype=d, device=device)
        self.level, self.change = t(rows.level), t(np.full((len(rows.ids), 3), np.nan) if rows.residual is None else rows.residual - base)
        self.has_level = torch.as_tensor(np.isfinite(rows.level), device=device)
        self.has_change = torch.as_tensor(np.isfinite(rows.residual) if rows.residual is not None else np.zeros((len(rows.ids), 3), bool), device=device)
        self.tool, self.block, self.phase = t(rows.tool, torch.long), t(rows.block, torch.long), t(rows.phase, torch.long)

    def tool_mean(self, each, i):
        names = torch.unique(self.tool[i])
        return torch.stack([each[self.tool[i] == t].mean() for t in names]).mean()

    def level_nll(self, out, i):
        ok = self.has_level[i]
        if not bool(ok.any()):
            return out["level"].sum() * 0
        sd = torch.sqrt((self.spread * torch.exp(out["level_log_sd"])) ** 2 + self.rows.sigma ** 2)
        e = (self.level[i] - self.center - self.spread * out["level"]) / sd
        each = 3.0 * torch.log1p(e ** 2 / 5) + torch.log(sd)
        return self.tool_mean(each[ok], i[ok])

    def change_nll(self, out, i):
        """Joint density of the residual changes; the error of the reading at the start is shared by all horizons."""
        ok = self.has_change[i]
        some = ok.any(1)
        if not bool(some.any()):
            return out["change"].sum() * 0
        i, ok = i[some], ok[some]
        w = torch.as_tensor(self.width, dtype=torch.float32, device=self.device)
        S = torch.diag_embed((w * torch.exp(out["change_log_sd"][some])) ** 2) + self.rows.sigma ** 2 * (torch.eye(3, device=self.device) + 1)
        low, _ = submatrix_cholesky(S.double(), ok)
        e = torch.where(ok, self.change[i] - w * out["change"][some], torch.zeros_like(self.change[i])).double()
        return -self.tool_mean(log_t(e[:, None], low, ok.sum(1), 5.0)[:, 0] / ok.sum(1), i).float()

    def alignment(self, parts):
        """Damage vectors of all sources of the batch against each other, at matched wear and age across tools. None without a pair, as in `ranking`."""
        d = torch.cat([o["damage"] for _, o in parts])
        i = torch.cat([k for k, _ in parts])
        ok = self.has_level[i]
        d, i = d[ok], i[ok]
        n = i.cpu().numpy()
        same = np.ones(len(n))
        if self.s.align == "unconditional":  # control: any two readings of different tools attract, whatever their wear
            t = self.rows.tool[n]
            pos = (t[:, None] != t[None]).astype(float) * (np.random.default_rng(len(n)).random((len(n), len(n))) < 0.2)
            pos, neg = np.maximum(pos, pos.T), (t[:, None] != t[None])
            neg = neg & (pos == 0)
        else:
            pos, neg, _ = matches.affinity(self.rows.level[n], self.rows.tool[n], same, same, self.s.match_error * self.rows.sigma, self.s.tolerance, self.rows.s[n], self.s.band or None)
        loss, pairs = matches.contrastive(d, torch.as_tensor(pos, dtype=torch.float32, device=self.device), torch.as_tensor(neg, device=self.device), self.tool[i])
        return loss if pairs else None

    def ranking(self, parts):
        """Order of the 400 s changes between tools at the same damage, where the readings can tell them apart."""
        rate, i = torch.cat([o["change"][:, 1] for _, o in parts]) * float(self.width[1]), torch.cat([k for k, _ in parts])
        ok = self.has_change[i, 1] & self.has_level[i]
        rate, i = rate[ok], i[ok]
        if len(i) < 2:
            return None
        n = i.cpu().numpy()
        one = np.ones(len(n))
        pos = matches.affinity(self.rows.level[n], self.rows.tool[n], one, one, self.s.match_error * self.rows.sigma, self.s.tolerance, self.rows.s[n], self.s.band or None)[0]
        sd = torch.full((len(i),), math.sqrt(2) * self.rows.sigma, device=self.device)
        loss, pairs = matches.ranking(rate, self.change[i, 1], sd, torch.as_tensor(pos, device=self.device), self.tool[i], float(self.width[1]))
        return loss if pairs else None

    def nuisance(self, out, i, corrupted, meta):
        """Probes of place, phase and corruption, and the covariance of the nuisance part with damage and rate beyond wear and context. What
        wear and context explain is always fitted on the other tools of the batch (B4)."""
        loss = F.binary_cross_entropy_with_logits(out["corrupt"], corrupted.float()) + F.cross_entropy(out["phase"], self.phase[i])
        known = self.block[i] >= 0
        if bool(known.any()):
            loss = loss + F.cross_entropy(out["block"][known], self.block[i][known])
        ok, tool = self.has_level[i], self.tool[i]
        names = torch.unique(tool[ok])
        if len(names) < 2:
            return loss
        x = (self.level[i][ok] - self.center) / self.spread
        A, tool = torch.cat([torch.ones_like(x)[:, None], x[:, None], x[:, None] ** 2, meta[ok].clamp(-5, 5)], 1).double(), tool[ok]
        n, d = beyond(A, out["nuisance"][ok], tool, names), beyond(A, torch.cat([out["damage"], out["rate"]], 1)[ok], tool, names)
        return loss + (n.T @ d / len(n)).pow(2).mean().float()


def beyond(A, v, tool, names, pull=1.0):
    """v without what the columns A explain, for every tool by a ridge regression on the other tools. The first column is the constant."""
    out, P = [], pull * torch.eye(A.shape[1], dtype=A.dtype, device=A.device)
    P[0, 0] = 1e-6
    for t in names:
        a, b = tool != t, tool == t
        out.append(v[b].double() - A[b] @ torch.linalg.solve(A[a].T @ A[a] + P, A[a].T @ v[a].double()))
    return torch.cat(out)


def corrupt(x, ok, share, rng):
    """Feature-level corruption of a few readings: noise at 10 or 20 dB on the tokens. Raw corruption is tested separately, on raw files."""
    hit = torch.as_tensor(rng.random(len(x)) < share, device=x.device)
    db = torch.as_tensor(rng.choice([10.0, 20.0], len(x)), dtype=x.dtype, device=x.device)
    each = (-1,) + (1,) * (x.dim() - 1)
    power = (x ** 2).mean(tuple(range(1, x.dim())), keepdim=True)
    noise = torch.randn_like(x) * torch.sqrt(power * 10 ** (-db.view(each) / 10))
    return torch.where(hit.view(each), x + noise, x), hit


def sizes(batches, floor=1e-4):
    """{term: mean absolute value over the batches that have it, at least `floor`}: what each term of an objective is divided by (4.2)."""
    return {k: max(float(np.mean([abs(float(v[k])) for v in batches if k in v])), floor) for k in dict.fromkeys(n for v in batches for n in v)}


def supervised(encoder, data, losses, tools, held, s, rng, epochs=None, least=0):
    """Fit the heads (and the adapters under them) on `tools`. held: rows whose predictions are recorded after every epoch.

    Returns (raw predictions [epoch, held, 4], held-out loss per epoch, history). epochs: train exactly so long, without looking at `held`.
    least: so many epochs at the least, whatever `held` says.
    """
    opt = torch.optim.AdamW([p for n, p in encoder.named_parameters() if not n.startswith(("guess", "next", "hidden"))], lr=s.lr, weight_decay=s.weight_decay)
    total, out, watch, history = epochs or s.epochs, [], [], []

    def values(index, rng):
        """{term: its value} on one batch."""
        parts, terms = [], dict(level=[], change=[], nuisance=[])
        for name, (i, x, ok, meta, num) in data.batch(index).items():
            x, hit = corrupt(x, ok, s.corruption, rng)
            o, i = encoder(name, x, ok, meta, num), torch.as_tensor(i, device=data.device)
            parts.append((i, o))
            terms["level"].append(losses.level_nll(o, i))
            if s.rate:
                terms["change"].append(losses.change_nll(o, i))
            if s.nuisance_weight:
                terms["nuisance"].append(losses.nuisance(o, i, hit, meta))
        value = {k: torch.stack(v).mean() for k, v in terms.items() if v}
        if s.align != "off":
            value["align"] = losses.alignment(parts)
        if s.rate and s.rank_weight:
            value["rank"] = losses.ranking(parts)
        return {k: v for k, v in value.items() if v is not None}  # an empty cell is skipped and never counts as a perfect score (4.2)
    encoder.train()
    before = rng.spawn(1)[0]
    with torch.no_grad():  # every term is divided by its mean absolute size on the training tools before the first update (4.2)
        reference = sizes([values(i, before) for i in data.landmarks(tools, before)])
    for e in range(total):
        for g in opt.param_groups:
            g["lr"] = s.lr * _lr(e, s.epochs, s.warmup)
        encoder.train()
        seen = []
        for index in data.landmarks(tools, rng):
            value = values(index, rng)
            weight = dict(level=1.0, change=2 * s.proxy_weight, nuisance=s.nuisance_weight, align=s.align_weight, rank=s.rank_weight)
            loss = sum(weight[k] * v / reference.setdefault(k, max(abs(float(v.detach())), 1e-4)) for k, v in value.items())
            opt.zero_grad()
            loss.backward()
            clipped(encoder.parameters(), s.clip, "reader")
            opt.step()
            seen.append({k: float(v.detach()) for k, v in value.items()})
        history.append({k: round(float(np.mean([v[k] for v in seen if k in v])), 4) for k in dict.fromkeys(n for v in seen for n in v)})
        if held is not None and len(held):
            raw, loss = predict(encoder, data, losses, held)
            out.append(raw)
            watch.append(loss)
            if epochs is None and e + 1 >= least and e - int(np.argmin(watch)) >= s.patience:
                break
    return out, watch, dict(history=history, reference=reference)


@torch.no_grad()
def predict(encoder, data, losses, index, batch=64):
    """(raw [n, 4] um, mean held-out loss) of the given rows."""
    encoder.eval()
    raw, total = np.full((len(index), 4), np.nan), []
    where = {int(j): k for k, j in enumerate(index)}
    for a in range(0, len(index), batch):
        for name, (i, x, ok, meta, num) in data.batch(index[a:a + batch]).items():
            o, t = encoder(name, x, ok, meta, num), torch.as_tensor(i, device=data.device)
            row = [where[int(j)] for j in i]
            raw[row, 0] = (losses.center + losses.spread * o["level"]).cpu().numpy()
            raw[row, 1:] = (o["change"].cpu().numpy() * losses.width) if losses.s.rate else np.nan
            total.append(float(losses.level_nll(o, t)) + (float(losses.change_nll(o, t)) if losses.s.rate else 0.0))
    return raw, float(np.mean(total))


@torch.no_grad()
def vectors(encoder, data, batch=64):
    """Label-free descriptions [n, 96] of all rows."""
    encoder.eval()
    n = len(data.rows.ids)
    out = np.zeros((n, en.SHARED + en.PRIVATE), np.float32)
    for a in range(0, n, batch):
        for name, (i, x, ok, meta, num) in data.batch(np.arange(a, min(n, a + batch))).items():
            full = ok if num is None else torch.cat([ok, num.abs().sum(-1) > 0], 1)
            out[i] = encoder.vector(name, encoder.project(name, x, num), full, meta).cpu().numpy()
    return out


@dataclass
class NeuralReader:
    encoder: object  # with heads, fitted on all training tools
    describer: object  # after self-supervision only; gives the description that the graph sees
    names: tuple
    scaler: object
    center: float
    spread: float
    width: np.ndarray
    rate: bool = True
    shown: tuple = (True, "tokens")  # see `look`

    @torch.no_grad()
    def __call__(self, events, tokens):
        n, tokens = len(events.ids), tokens if self.shown == (True, "tokens") else {i: look(v, *self.shown) for i, v in tokens.items()}
        raw, vec = np.full((n, 4), np.nan), np.zeros((n, en.SHARED + en.PRIVATE), np.float32)
        device = next(self.encoder.parameters()).device
        self.encoder.eval(), self.describer.eval()
        meta = self.scaler(events.meta)
        for k in np.unique(events.src):
            name, i = self.names[k], np.flatnonzero(events.src == k)
            if name not in self.encoder.sources:
                continue
            items = [tokens[events.ids[j]] for j in i]
            f = lambda key: torch.as_tensor(np.stack([v[key] for v in items]).astype(np.float32), device=device)
            x, ok, m, num = f("tokens"), f("valid") > 0.5, torch.as_tensor(meta[i], dtype=torch.float32, device=device), f("numbers") if "numbers" in items[0] else None
            o = self.encoder(name, x, ok, m, num)
            raw[i, 0] = (self.center + self.spread * o["level"]).cpu().numpy()
            if self.rate:
                raw[i, 1:] = o["change"].cpu().numpy() * self.width
            full = ok if num is None else torch.cat([ok, num.abs().sum(-1) > 0], 1)
            vec[i] = self.describer.vector(name, self.describer.project(name, x, num), full, m).cpu().numpy()
        return raw, vec


def fit_neural(rows, store, sources, widths, groups, s, seed, device, compact=False):
    """Self-supervision on all training tools, then cross-fitted heads and one fit on all.

    The number of epochs behind the readings of a group is chosen by a model that never saw that group: it is trained without the group and without one or
    two other tools, and these say when to stop. (The best numbers of the other cross-fitted models would not do. Those have trained on the group, so
    its labels would have a say in its own readings.) The reader for new tools takes the median of what every group said.
    Returns (raw out-of-tool predictions [n, 4], reader without its scaler, vectors [n, 96], report).
    """
    torch.manual_seed(seed)
    rng, data = np.random.default_rng([seed, 1]), Tensors(rows, store, sources, device)
    tools = np.unique(rows.tool)
    blocks = int(max(rows.block.max() + 1, 1))
    encoder = (en.CompactEvents if compact else en.EventEncoder)({k: v for k, v in widths.items() if sources.index(k) in set(rows.src)}, blocks).to(device)
    if compact:
        [encoder.measure(sources.names[k], v[0]) for k, v in data.kept.items()]
    report = dict(pretrain=[], folds=[])
    if s.pretrain_epochs:
        epochs = s.pretrain_epochs
        if s.stop and epochs > 1 and len(tools) > 2:  # as many epochs as were best for two training tools left out, then once more on all
            held = np.random.default_rng([seed, 13]).choice(tools, 2 if len(tools) > 4 else 1, replace=False)
            _, watch, *_ = pretrain(copy.deepcopy(encoder), data, np.setdiff1d(tools, held), s, np.random.default_rng([seed, 14]), held)
            epochs = int(np.argmin([v[-1] for v in watch])) + 1
            report["pretrain_watch"] = watch
        report["pretrain"], _, report["pretrain_steps"], first = pretrain(encoder, data, tools, s, rng, epochs=epochs)
        report["pretrain_reference"] = [first.get(j) for j in range(3)]
    describer = copy.deepcopy(encoder).eval().requires_grad_(False)

    def losses_of(use):
        c, sp, wd, base = scales(rows, use)
        return Losses(rows, s, c, sp, wd, device, base)
    raw, runs = np.full((len(rows.ids), 4), np.nan), []
    for k, g in enumerate(groups):
        held, fit = np.flatnonzero(np.isin(rows.tool, g)), np.array([t for t in tools if t not in g])
        stop, used = np.sort(np.random.default_rng([seed, 15, k]).choice(fit, 2 if len(fit) > 4 else 1, replace=False)) if len(fit) > 1 else np.zeros(0, int), s.epochs
        if len(stop):
            inner = np.setdiff1d(fit, stop)
            torch.manual_seed(1000 * seed + 2 * k)  # dropout too: how long another model trained must not show in this one
            _, watch, _ = supervised(copy.deepcopy(describer).requires_grad_(True), data, losses_of(np.isin(rows.tool, inner)), inner, np.flatnonzero(np.isin(rows.tool, stop)), s, np.random.default_rng([seed, 2, k]))
            used = int(np.argmin(watch)) + 1
        m = copy.deepcopy(describer).requires_grad_(True)
        torch.manual_seed(1000 * seed + 2 * k + 1)
        p, watch, info = supervised(m, data, losses_of(np.isin(rows.tool, fit)), fit, held, s, np.random.default_rng([seed, 2, k]), least=used)
        raw[held] = p[used - 1]
        runs.append(int(np.argmin(watch)))
        report["folds"].append(dict(held=[int(t) for t in g], best=runs[-1], used=used, stopped_by=[int(t) for t in stop], watch=np.round(watch, 4).tolist(), **info))
    epochs = int(np.median(runs)) + 1
    m = copy.deepcopy(describer).requires_grad_(True)
    losses = losses_of(np.ones(len(rows.ids), bool))
    *_, info = supervised(m, data, losses, tools, None, s, np.random.default_rng([seed, 3]), epochs)
    report |= dict(epochs=epochs, final=info)
    reader = NeuralReader(m.eval().requires_grad_(False), describer, sources.names, None, losses.center, losses.spread, losses.width, s.rate)
    return raw, reader, vectors(describer, data), report
