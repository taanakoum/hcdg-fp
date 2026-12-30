"""Competitors that fill in what is missing, on top of a finished and frozen V5 network.

    impute-diffusion   the embedding of a missing source by denoising diffusion, 100 cosine steps
    impute-matching    the same by conditional flow matching, 32 Heun steps
    life-matching      the logarithm of a remaining life by flow matching, on complete lives only: it knows nothing of censoring

The first two are fitted on pairs that were really seen together: what a source said, and the history without it. Sixteen draws are read by the experts as if the
source had spoken, and the sixteen forecast laws are averaged. A draw is no observation: the utility network, the router and every explanation see the source as
missing. The direct alternative is the network's own forecast without the source, which is in every seal (`loss_view<S>`).
"""

import math

import torch
from torch import nn

from .. import common, registry
from ..views import MASKS, SOURCES
from . import tasks
from .model import FULL, sparing

WIDTH, BLOCKS, TIME, DRAWS = 512, 4, 64, 16
STEPS = dict(diffusion=100, matching=32)
_IN = torch.tensor([[bool(s >> m & 1) for m in range(SOURCES)] for s in range(MASKS)])
CLOCK = 10


def time_code(s):
    """[..., 64]: sines and cosines of a time in [0, 1] at 32 frequencies from 1 to 1000"""
    f = torch.exp(torch.linspace(0, math.log(1000.0), TIME // 2, dtype=s.dtype, device=s.device)) * 2 * math.pi / 4
    x = s[..., None] * f
    return torch.cat([torch.sin(x), torch.cos(x)], -1)


class Residual(nn.Module):
    """[value, time, condition] -> value: four residual blocks of width 512. The last map starts at zero."""

    def __init__(self, value, condition):
        super().__init__()
        self.enter = nn.Linear(value + TIME + condition, WIDTH)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH)) for _ in range(BLOCKS))
        self.leave = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, value))
        nn.init.zeros_(self.leave[-1].weight)
        nn.init.zeros_(self.leave[-1].bias)

    def forward(self, x, s, condition):
        z = self.enter(torch.cat([x, time_code(s), condition], -1))
        for b in self.blocks:
            z = z + b(z)
        return self.leave(z)


# two ways to learn a conditional law from samples

def cosine(steps=STEPS["diffusion"]):
    """Share of the signal that is left after every step, [steps + 1] from 1 to nearly 0"""
    t = torch.arange(steps + 1, dtype=torch.float64) / steps
    a = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    beta = (1 - a[1:] / a[:-1]).clamp(max=0.999)
    return torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - beta, 0)])


def diffusion_loss(net, x, condition, generator=None):
    """Mean squared error of the noise at a random step"""
    a = cosine().to(x)
    t = torch.randint(1, len(a), (len(x),), generator=generator, device=x.device)
    e = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    noisy = torch.sqrt(a[t])[:, None] * x + torch.sqrt(1 - a[t])[:, None] * e
    return ((net(noisy, t / (len(a) - 1.0), condition) - e) ** 2).mean(-1)


def diffusion_sample(net, noise, condition):
    """Ancestral sampling. noise [101, N, d]: the start and one innovation per step, so that a draw can be repeated"""
    a = cosine().to(noise)
    x = noise[0]
    for i in range(len(a) - 1, 0, -1):
        s = torch.full(x.shape[:-1], i / (len(a) - 1.0), dtype=x.dtype, device=x.device)
        e = net(x, s, condition)
        clean = ((x - torch.sqrt(1 - a[i]) * e) / torch.sqrt(a[i])).clamp(-6, 6)  # standardized values; an early step would otherwise blow up its rounding
        b = 1 - a[i] / a[i - 1]
        mean = torch.sqrt(a[i - 1]) * b / (1 - a[i]) * clean + torch.sqrt(1 - b) * (1 - a[i - 1]) / (1 - a[i]) * x
        x = mean + torch.sqrt(b * (1 - a[i - 1]) / (1 - a[i])) * noise[len(a) - i] if i > 1 else mean
    return x


def matching_loss(net, x, condition, generator=None):
    """Regression of x - noise on the straight line between them"""
    s = torch.rand(len(x), generator=generator, device=x.device, dtype=x.dtype)
    e = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    return ((net((1 - s)[:, None] * e + s[:, None] * x, s, condition) - (x - e)) ** 2).mean(-1)


def heun(net, x, condition, backward=False, steps=STEPS["matching"]):
    """Follows the learned field from noise (0) to data (1), or back"""
    h = (-1.0 if backward else 1.0) / steps
    for i in range(steps):
        s = (steps - i if backward else i) / steps
        at = lambda v: torch.full(x.shape[:-1], v, dtype=x.dtype, device=x.device)
        k = net(x, at(s), condition)
        x = x + h / 2 * (k + net(x + h * k, at(s + h), condition))
    return x


# pairs

def paired(net, study, assets, device="cpu", chunk=16):
    """What a frozen network saw at every query of some assets: {history [N, 8, d], source [N, 3, d], there [N, 3], valid [N, 8], since [N, 10], asset [N]}"""
    rows = {k: [] for k in ("history", "source", "there", "valid", "since", "asset")}
    net.eval()
    with torch.no_grad():
        for n, a in enumerate(assets):
            reveals = study.reveals(a)
            for i in range(0, len(reveals), chunk):
                b = study.pack(reveals[i:i + chunk]).to(device)
                s = net.encode(b)
                rows["history"].append(s.history.float()), rows["source"].append(s.evidence.e.float()), rows["there"].append(s.evidence.there), rows["valid"].append(b.mask_valid)
                rows["since"].append(since(net, s)), rows["asset"].append(torch.full((len(b),), n, device=b.device))
    return {k: torch.cat(v) for k, v in rows.items()}


def since(net, state):
    """[Q, 10]: exposure since the last recording, the only age that is known of something that never came"""
    q = len(state.batch)
    return net._times(state, torch.full((q, 1), math.nan, dtype=torch.float64, device=state.history.device))[:, 0, 0, 2 * CLOCK:3 * CLOCK].float()


def condition(history, m, s, since_):
    """[N, d + 16]: history without the source, which source is asked for, which are there, exposure since the last recording"""
    one = torch.nn.functional.one_hot(m, SOURCES).to(history)
    return torch.cat([history, one, _IN.to(history.device)[s].to(history), since_], -1)


class Imputer(nn.Module):
    """Law of the embedding of a source that is not there"""

    def __init__(self, dim, kind):
        super().__init__()
        self.kind, self.options = kind, dict(dim=dim, kind=kind)
        self.net = Residual(dim, dim + 2 * SOURCES + CLOCK)
        self.register_buffer("mean", torch.zeros(SOURCES, dim))
        self.register_buffer("sd", torch.ones(SOURCES, dim))

    def scale(self, data):
        """Standardization from the training assets only"""
        for m in range(SOURCES):
            x = data["source"][data["there"][:, m], m]
            if len(x) > 1:
                self.mean[m], self.sd[m] = x.mean(0), x.std(0).clamp(min=1e-3)

    def loss(self, history, x, m, s, since_, generator=None):
        z = (x - self.mean[m]) / self.sd[m]
        return dict(diffusion=diffusion_loss, matching=matching_loss)[self.kind](self.net, z, condition(history, m, s, since_), generator)

    def innovations(self, shape, generator):
        n = STEPS["diffusion"] + 1 if self.kind == "diffusion" else 1
        return torch.randn(n, *shape, generator=generator)

    def sample(self, history, m, s, since_, noise):
        """[N, d] in the units of the network"""
        c = condition(history, m, s, since_)
        z = diffusion_sample(self.net, noise, c) if self.kind == "diffusion" else heun(self.net, noise[0], c)
        return z * self.sd[m] + self.mean[m]


def examples(data):
    """(query, source, view) of every pair that was really there: the source arrived, and the view without it can occur"""
    q, m, s = [], [], []
    for k in range(SOURCES):
        for v in range(MASKS):
            if not v >> k & 1:
                i = (data["there"][:, k] & data["valid"][:, v]).nonzero()[:, 0]
                q.append(i), m.append(torch.full_like(i, k)), s.append(torch.full_like(i, v))
    return torch.cat(q), torch.cat(m), torch.cat(s)


def fit_imputer(net, study, kind, schedule, seed, folder=None, device="cpu", size=256, stop_after=None):
    """(Imputer or None if the job goes on later, log)"""
    from .. import optim
    torch.manual_seed(common.manifests.stream_seed(seed, stage="impute", what="initial weights", kind=kind))
    made = Imputer(net.config.dim, kind).to(device)
    data, judge = paired(net, study, study.training, device), paired(net, study, study.validation, device) if study.validation else None
    made.scale(data)
    q, m, s = examples(data)
    w = 1 / torch.bincount(data["asset"][q], minlength=int(data["asset"].max()) + 1).double()  # every asset with the same weight
    chance = w[data["asset"][q]]

    def of(data, q, m, s, generator):
        return made.loss(data["history"][q, s], data["source"][q, m], m, s, data["since"][q], generator)

    def step(epoch, i, rng):
        g = torch.Generator(device=device).manual_seed(int(rng.integers(2 ** 62)))
        at = torch.multinomial(chance, min(size, len(q)), replacement=True, generator=g)
        yield of(data, q[at], m[at], s[at], g).mean()

    def validate(epoch):
        """The same noise after every epoch, so that epochs compare"""
        a, b, c = examples(judge)
        if not len(a):
            return None
        g = torch.Generator(device=device).manual_seed(0)
        return float(torch.stack([of(judge, a, b, c, g).mean() for _ in range(4)]).mean())
    have = judge is not None and len(examples(judge)[0])
    r = optim.loop(made, optim.groups([(made.net, "new")], dict(schedule.rates), literal=True), step, validate if have else None, schedule, max(1, -(-len(q) // size)), seed, f"impute {kind}", folder, stop_after=stop_after,
                   about=dict(scope=study.train_scope.digest))
    return (None, None) if r is None else (made, dict(epoch=r.epoch, validation=r.best, pairs=len(q), history=r.history))


class Filled:
    """A V5 network that reads sixteen draws of what is missing. Sources that a data set does not have are never drawn."""

    def __init__(self, net, imputer, draws=DRAWS):
        self.net, self.imputer, self.draws, self.fits = net.eval(), imputer.eval(), draws, net.fits

    def eval(self):
        return self

    def plan(self, dataset):
        return self.net.plan(dataset)

    def __call__(self, batch, masks=None, beta=None, override=None):
        g = torch.Generator().manual_seed(common.manifests.stream_seed(0, what="draws of an imputation"))
        have = torch.tensor([bool(v) for v in registry.SOURCES[batch.dataset]] + [False] * (SOURCES - len(registry.SOURCES[batch.dataset])), device=batch.device)

        def fill(state, view):
            """(tokens [Q, S, 3, d], asked for [Q, S, 3]) of one draw"""
            n, s = view.shape
            missing = ~_IN.to(view.device)[view] & have
            d = state.history.shape[-1]
            noise = self.imputer.innovations((n, 1, SOURCES, d), g).to(state.history).expand(-1, -1, s, -1, -1)  # one innovation per query and source, shared by the views
            q = torch.arange(n, device=view.device)[:, None, None].expand(n, s, SOURCES)
            v, m = view[..., None].expand(n, s, SOURCES), torch.arange(SOURCES, device=view.device).expand(n, s, SOURCES)
            i = missing.nonzero(as_tuple=True)
            out = state.history.new_zeros(n, s, SOURCES, d)
            if len(i[0]):
                x = self.imputer.sample(state.history[q[i], v[i]].float(), m[i], v[i], since(self.net, state)[q[i]], noise[(slice(None), *i)].float())
                out = out.index_put(i, x.to(out.dtype))
            return out, missing
        return sparing(self.net, batch, torch.full((len(batch), 1), FULL) if masks is None else masks, draws=self.draws, fill=fill)


# lifetimes

class LifeMatching(nn.Module):
    """log(t / 1000 s) of an observed life given what the experts made of a query. In one dimension the field moves points without letting them pass each other,
    so the chance to outlive t is the chance of the noise beyond the point from which t came."""

    GRID = 256

    def __init__(self, dim, names):
        super().__init__()
        self.names, self.options = tuple(names), dict(dim=dim, names=list(names))
        self.net = nn.ModuleDict({tasks.key(registry.task(n)): Residual(1, dim) for n in names})
        self.register_buffer("mean", torch.zeros(len(names)))
        self.register_buffer("sd", torch.ones(len(names)))

    def loss(self, name, z, seconds, generator=None):
        i = self.names.index(name)
        x = (torch.log(seconds / 1000.0) - self.mean[i]) / self.sd[i]
        return matching_loss(self.net[tasks.key(registry.task(name))], x[:, None].float(), z, generator)

    def log_survival(self, name, z, seconds):
        """z [N, d], seconds [T] -> log S [N, T]"""
        i, net = self.names.index(name), self.net[tasks.key(registry.task(name))]
        x = (torch.log(seconds.double().clamp(min=1e-3) / 1000.0) - self.mean[i]) / self.sd[i]
        grid = torch.linspace(-8, 8, self.GRID, device=z.device)
        with torch.no_grad():
            back = [heun(net, grid.repeat(len(c))[:, None], c.repeat_interleave(self.GRID, 0), backward=True)[:, 0].reshape(len(c), -1) for c in z.split(64)]
            back = torch.cat(back).double()  # the noise from which every point came
        back = torch.cummax(back, 1).values + torch.linspace(0, 1e-9, self.GRID, device=z.device, dtype=torch.float64)  # monotone up to the error of the steps
        j = ((x.clamp(-8, 8) + 8) / 16 * (self.GRID - 1)).clamp(0, self.GRID - 1.000001)
        k, u = j.long(), j - j.long()
        e = back[:, k] * (1 - u) + back[:, k + 1] * u
        e = e + (x - x.clamp(-8, 8))  # beyond the grid with slope one
        return torch.where(seconds > 0, torch.special.log_ndtr(-e), torch.zeros_like(e))


def lifetimes(net, study, assets, names, device="cpu", chunk=16):
    """{task: (vectors [N, d], seconds [N], asset [N])} of the lives that were seen to end"""
    out = {n: ([], [], []) for n in names}
    from ..targets import OBSERVED
    with torch.no_grad():
        for k, a in enumerate(assets):
            reveals = study.reveals(a)
            for i in range(0, len(reveals), chunk):
                b = study.pack(reveals[i:i + chunk]).to(device)
                y = net(b, draws=1, vectors=True)
                for n, t in study.supervision.batch(b.query_ids, [registry.task(v) for v in names if v in y.vectors]).items():
                    ok = ((t.code == OBSERVED) & (t.value > 0)).to(device)
                    if bool(ok.any()):
                        out[n][0].append(y.vectors[n][ok, 0].float()), out[n][1].append(t.value.to(device)[ok]), out[n][2].append(torch.full((int(ok.sum()),), k, device=device))
    return {n: tuple(torch.cat(v) for v in x) for n, x in out.items() if x[0]}


def fit_life(net, study, schedule, seed, folder=None, device="cpu", size=256, stop_after=None):
    from .. import optim
    names = [n for n in net.names if registry.task(n).head == "survival"]
    data = lifetimes(net, study, study.training, names, device)
    names = [n for n in names if n in data]
    if not names:
        raise common.contracts.Unsupported("no_complete_life", "no life of the training assets was seen to end")
    judge = lifetimes(net, study, study.validation, names, device) if study.validation else {}
    torch.manual_seed(common.manifests.stream_seed(seed, stage="life matching", what="initial weights"))
    made = LifeMatching(net.config.dim, names).to(device)
    for i, n in enumerate(names):
        x = torch.log(data[n][1] / 1000.0)
        made.mean[i], made.sd[i] = x.mean(), x.std().clamp(min=1e-3) if len(x) > 1 else 1.0

    def step(epoch, i, rng):
        g = torch.Generator(device=device).manual_seed(int(rng.integers(2 ** 62)))
        for n in names:
            z, t, a = data[n]
            w = (1 / torch.bincount(a).double())[a]
            at = torch.multinomial(w, min(size, len(t)), replacement=True, generator=g)
            yield made.loss(n, z[at], t[at], g).mean() / len(names)

    def validate(epoch):
        g = torch.Generator(device=device).manual_seed(0)
        return float(sum(torch.stack([made.loss(n, v[0], v[1], g).mean() for _ in range(8)]).mean() for n, v in judge.items()) / len(judge))
    r = optim.loop(made, optim.groups([(made.net, "new")], dict(schedule.rates), literal=True), step, validate if judge else None, schedule, max(1, -(-max(len(v[1]) for v in data.values()) // size)), seed, "life matching", folder,
                   stop_after=stop_after, about=dict(scope=study.train_scope.digest))
    return (None, None) if r is None else (made, dict(epoch=r.epoch, validation=r.best, lives={n: len(v[1]) for n, v in data.items()}, history=r.history,
                                                       note="complete lives only: the law is that of assets whose end was seen, never the primary model for censored ones"))


class LifeMatched:
    """The network with another law for the lifetimes that the comparator has learned; everything else is untouched. The comparator speaks of lives that go on,
    so the chance of having ended already stays that of the network."""

    def __init__(self, net, life):
        self.net, self.life, self.fits = net.eval(), life.eval(), net.fits

    def eval(self):
        return self

    def plan(self, dataset):
        return self.net.plan(dataset)

    def __call__(self, batch, masks=None, beta=None, override=None):
        y = sparing(self.net, batch, torch.full((len(batch), 1), FULL) if masks is None else masks, vectors=True)
        params = dict(y.params.items())
        for n in self.life.names:
            if n not in params:
                continue
            t, f = registry.task(n), self.fits[n]
            fine = (params[n].shape[-1] - 2) // f.bins
            at = torch.arange(f.bins * fine + 2, dtype=torch.float64, device=batch.device) * t.width / fine
            z = y.vectors[n].float()
            s = self.life.log_survival(n, z.flatten(0, 1), at).unflatten(0, z.shape[:2])
            step = (s[..., :-1] - s[..., 1:]).clamp(min=1e-12)
            logit = lambda a: a + torch.log(-torch.expm1(-a))
            params[n] = torch.cat([params[n][..., :1].to(s), logit(step[..., -1:]), logit(step[..., :-1])], -1)
        y.params = params
        return y
