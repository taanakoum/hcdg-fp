"""Candidate graphs and discovery methods (handbook section 9). Exploratory: no forecast module imports this one.

The physical graph is an assumption, not a finding. An added parent would have to pass the simulation, stability and
null-control checks of section 9.3 (gate G5) before it could enter a model, and would then count as predictive only.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

ENABLED = False

# observed or latent nodes; order is not causal
NODES = ("exposure", "rate", "wear", "load", "force", "photo", "report", "grade")
MEASUREMENTS = ("force", "photo", "report", "grade")


@dataclass(frozen=True)
class Graph:
    """edges: (parent, child, lag in passes)."""
    name: str
    edges: frozenset
    note: str = ""


_CORE = frozenset({("exposure", "wear", 0), ("rate", "wear", 0), ("wear", "wear", 1), ("wear", "force", 0),
                   ("wear", "photo", 0), ("wear", "grade", 0), ("force", "report", 0), ("photo", "report", 0)})
CANDIDATES = (
    Graph("G0", _CORE, "the model in use: static rate, exposure clock"),
    Graph("G1", _CORE | {("load", "force", 0)}, "load changes the force reading only"),
    Graph("G2", _CORE | {("load", "force", 0), ("load", "wear", 1)}, "earlier load changes later wear"),
    Graph("G3", _CORE | {("load", "force", 0), ("load", "wear", 1), ("wear", "load", 1)}, "G2 with feedback"),
)


def check(graph):
    """Reject edges that contradict the setting: unknown nodes, effects backwards in time, a reading that causes
    wear or load, a changing rate, or a cycle within one pass."""
    for parent, child, lag in graph.edges:
        if parent not in NODES or child not in NODES:
            raise ValueError(f"unknown node in {parent} -> {child}")
        if lag < 0:
            raise ValueError(f"{parent} -> {child} runs backwards in time")
        if parent in MEASUREMENTS and child not in MEASUREMENTS:
            raise ValueError(f"the reading {parent} cannot cause {child}")
        if child in ("exposure", "rate"):
            raise ValueError(f"{child} has no parents in the core")
    a = np.zeros((len(NODES), len(NODES)))
    for parent, child, lag in graph.edges:
        if lag == 0:
            a[NODES.index(parent), NODES.index(child)] = 1
    if np.trace(np.linalg.matrix_power(np.eye(len(NODES)) + a, len(NODES))) > len(NODES):
        raise ValueError(f"{graph.name} has a cycle within one pass")
    return graph


# Run-level study (D-053). A graph is a boolean array [parent, child, lag in runs].
OBSERVED = ("wear", "force", "ratio", "chip", "texture")
P = len(OBSERVED)
LOAD_EDGE = (1, 0, 1)  # force(t-1) -> wear(t): a load that force reveals drives later wear
ALLOWED = np.zeros((P, P, 2), bool)
ALLOWED[0, 1:, 0] = True  # within a run only wear acts on readings
ALLOWED[:, :, 1] = True
ALPHA = 0.01


def expected(kind):
    """Edges among the observed series implied by G1, G2 or G3 when the load is persistent."""
    a = np.zeros_like(ALLOWED)
    a[0, 1:, 0] = a[0, 0, 1] = a[1, 1, 1] = True
    if kind in ("G2", "G3"):
        a[LOAD_EDGE] = True
    if kind == "G3":
        a[0, 1, 1] = True
    return a


def simulate(rng, kind, runs, generator="gamma", life=None):
    """Tools with known graph. runs: runs per tool. Returns one array [run, node] per tool.
    life: number of runs that the wear of a whole life is spread over; None: 7.5 um per run whatever their number."""
    out = []
    for n in runs:
        tool = rng.normal(0, 0.35)  # persistent load
        wear, load, own, rows = rng.normal(28, 5), 0.0, rng.normal(0, 0.15), []
        for _ in range(n):
            before = load
            load = tool + rng.normal(0, 0.15) + (0.006 * (wear - 60) if kind == "G3" else 0.0)
            pace = own + (before if kind in ("G2", "G3") else 0.0) + (0 if kind in ("G2", "G3") else rng.normal(0, 0.01))
            mean = 7.5 * (life / n if life else 1.0) * np.exp(pace)
            wear += rng.gamma(mean / 1.5, 1.5) if generator == "gamma" else mean * rng.lognormal(-0.08, 0.4)
            w = (wear - 60) / 30
            bend = np.tanh if generator != "gamma" else (lambda x: x)
            rows.append([wear + rng.normal(0, 4), 0.5 * bend(w) + load + rng.normal(0, 0.1),
                         0.6 * bend(w) + rng.normal(0, 0.5), -0.7 * bend(w) + rng.normal(0, 0.5),
                         0.8 * bend(w) + rng.normal(0, 0.5)])
            if life and wear > 250 and len(rows) >= 5:
                break  # like a real record, it ends soon after the limit; feedback can otherwise run away
        out.append(np.array(rows))
    return out


def prepare(tools, version):
    """levels: the common linear trend in run number removed; changes: run-to-run differences. Then unit variance."""
    if version == "changes":
        tools = [np.diff(x, axis=0) for x in tools]
    else:
        t = np.concatenate([np.arange(len(x)) for x in tools])
        slope, level = np.polyfit(t, np.concatenate(tools), 1)
        tools = [x - level - slope * np.arange(len(x))[:, None] for x in tools]
    x = np.concatenate(tools)
    return [(v - x.mean(0)) / x.std(0) for v in tools]


def _links():
    return {j: {(i, -lag): "-?>" for i in range(P) for lag in (0, 1) if ALLOWED[i, j, lag]}
            | {(i, 0): "<?-" for i in range(1, P) if j == 0} for j in range(P)}


def _read(graph):
    a = np.zeros_like(ALLOWED)
    a[:, :, 0], a[:, :, 1] = graph[:P, :P, 0] == "-->", np.isin(graph[:P, :P, 1], ("-->", "o->", "<->"))
    return a & ALLOWED


def _tigramite(tools, method, test="parcorr"):
    from tigramite import data_processing
    from tigramite.independence_tests.gpdc import GPDC
    from tigramite.independence_tests.parcorr import ParCorr
    ci = ParCorr(significance="analytic") if test == "parcorr" else GPDC(significance="analytic")
    if method == "j-pcmci+":
        from tigramite.jpcmciplus import JPCMCIplus
        # tools as contexts: one dummy node takes up what differs between tools
        k = len(tools)
        dummy = {m: np.column_stack([x, np.repeat(np.eye(k)[m][None, :-1], len(x), axis=0)]) for m, x in enumerate(tools)}
        frame = data_processing.DataFrame(dummy, analysis_mode="multiple", vector_vars={
            **{i: [(i, 0)] for i in range(P)}, P: [(P + q, 0) for q in range(k - 1)]})
        links = _links()
        for j in range(P):
            links[j][P, 0] = "-?>"
        links[P] = {(j, 0): "<?-" for j in range(P)}
        from tigramite.independence_tests.parcorr_mult import ParCorrMult
        run = JPCMCIplus({**{i: "system" for i in range(P)}, P: "space_dummy"}, dataframe=frame,
                         cond_ind_test=ParCorrMult(significance="analytic"))
        return _read(run.run_jpcmciplus(tau_max=1, pc_alpha=ALPHA, link_assumptions=links)["graph"])
    frame = data_processing.DataFrame(dict(enumerate(tools)), analysis_mode="multiple")
    if method == "lpcmci":
        from tigramite.lpcmci import LPCMCI
        links = {j: {k: {"-?>": "o?>", "<?-": "<?o"}[v] for k, v in d.items()} for j, d in _links().items()}
        return LPCMCI(frame, ci).run_lpcmci(tau_max=1, pc_alpha=ALPHA, link_assumptions=links)["graph"]
    from tigramite.pcmci import PCMCI
    return _read(PCMCI(frame, ci).run_pcmciplus(tau_max=1, pc_alpha=ALPHA, link_assumptions=_links())["graph"])


def pcmci_plus(tools):
    return _tigramite(tools, "pcmci+")


def pcmci_plus_gpdc(tools):
    return _tigramite(tools, "pcmci+", "gpdc")


def j_pcmci_plus(tools):
    return _tigramite(tools, "j-pcmci+")


def lpcmci(tools):
    """Links that may be causal; '<->' (hidden common cause) and circle marks are kept as adjacencies."""
    g = _tigramite(tools, "lpcmci")
    return (g != "") & ALLOWED


def lagged(tools):
    """Rows of all runs that have a predecessor: values now, values before, tool number."""
    now, before = (np.concatenate([x[a:b] for x in tools]) for a, b in ((1, None), (0, -1)))
    return now, before, np.repeat(np.arange(len(tools)), [len(x) - 1 for x in tools])


def invariant_prediction(tools, alpha=0.05):
    """Parents of the next wear value: variables in every set whose residuals have equal mean and variance in all tools.

    Tools stand in for environments. They were not set by an intervention, so this is a stability check only.
    """
    now, before, tool = lagged(tools)
    y, accepted = now[:, 0], []
    for mask in range(2 ** P):
        chosen = [i for i in range(P) if mask >> i & 1]
        x = np.column_stack([np.ones(len(y)), before[:, chosen]])
        e = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        groups = [e[tool == t] for t in range(len(tools))]
        if 2 * min(stats.f_oneway(*groups).pvalue, stats.levene(*groups).pvalue) > alpha:
            accepted.append(set(chosen))
    a = np.zeros_like(ALLOWED)
    for i in set.intersection(*accepted) if accepted else ():
        a[i, 0, 1] = True
    return a


def acyclicity(a0):
    """tr exp(A o A) - p: zero exactly when the within-run graph has no cycle."""
    from scipy.linalg import expm
    return float(np.trace(expm(a0 * a0)) - len(a0))


def dynotears(tools, penalty=0.05, threshold=0.15, mask=ALLOWED):
    """Linear lagged graph: least squares + L1 with the acyclicity constraint by augmented Lagrangian."""
    from scipy.linalg import expm
    from scipy.optimize import minimize
    now, before, tool = lagged(tools)
    w = 1 / np.bincount(tool)[tool] / len(tools)  # tools count equally
    x = np.concatenate([now, before], axis=1)
    free = np.concatenate([mask[:, :, 0], mask[:, :, 1]]).ravel()
    free &= ~np.concatenate([np.eye(P, dtype=bool), np.zeros((P, P), bool)]).ravel()
    gram, cross, total = x.T @ (w[:, None] * x), x.T @ (w[:, None] * now), (w[:, None] * now ** 2).sum()

    def split(v):
        b = np.zeros(2 * P * P)
        b[free] = v[:free.sum()] - v[free.sum():]
        return b.reshape(2 * P, P)

    def objective(v, rho, mult):
        b = split(v)
        loss = 0.5 * (total - 2 * (b * cross).sum() + (b * (gram @ b)).sum())
        grad = gram @ b - cross
        e = expm(b[:P] * b[:P])
        h = np.trace(e) - P
        grad[:P] += (rho * h + mult) * e.T * 2 * b[:P]
        g = grad.ravel()[free]
        return loss + 0.5 * rho * h * h + mult * h + penalty * v.sum(), np.concatenate([g + penalty, penalty - g])
    v, rho, mult, h = np.zeros(2 * free.sum()), 1.0, 0.0, np.inf
    while rho < 1e12:
        v = minimize(objective, v, (rho, mult), jac=True, bounds=[(0, None)] * len(v)).x
        new = acyclicity(split(v)[:P])
        if new < 1e-8:
            break
        rho, mult, h = (rho * 10 if new > 0.25 * h else rho), mult + rho * new, new
    b = split(v)
    return np.stack([abs(b[:P]) > threshold, abs(b[P:]) > threshold], axis=-1) & mask


def rhino(tools, seed=0, steps=800, sparsity=4.0, mask=ALLOWED):
    """Compact version of Rhino: neural effects, an edge probability per link, and noise whose scale depends on the
    past. Gaussian noise replaces the spline flow of the original."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    now, before, tool = lagged(tools)
    x = torch.tensor(np.stack([now, before], axis=-1), dtype=torch.float32)  # [row, parent, lag]
    w = torch.tensor(1 / np.bincount(tool)[tool] / len(tools), dtype=torch.float32)
    allowed = torch.tensor(mask & ~np.stack([np.eye(P, dtype=bool), np.zeros((P, P), bool)], -1))
    logits = torch.nn.Parameter(torch.zeros(P, P, 2))
    code = torch.nn.Parameter(torch.randn(P, 2, 4) * 0.1)
    inner = torch.nn.Sequential(torch.nn.Linear(5, 16), torch.nn.GELU(), torch.nn.Linear(16, 8))
    outer = torch.nn.Sequential(torch.nn.Linear(8 + P, 16), torch.nn.GELU(), torch.nn.Linear(16, 1))
    scale = torch.nn.Sequential(torch.nn.Linear(8 + P, 8), torch.nn.GELU(), torch.nn.Linear(8, 1))
    params = [logits, code, *inner.parameters(), *outer.parameters(), *scale.parameters()]
    opt, n, who = torch.optim.Adam(params, lr=1e-2), len(x), torch.eye(P)
    for step in range(steps):
        u = torch.rand(P, P, 2).clamp(1e-6, 1 - 1e-6)
        a = torch.sigmoid((logits + torch.log(u) - torch.log1p(-u)) / 0.5) * allowed
        parts = inner(torch.cat([x[..., None], code.expand(n, P, 2, 4)], -1))  # [row, parent, lag, 8]
        z = torch.einsum("ijl,nilh->njh", a, parts)
        past = torch.einsum("ij,nih->njh", a[..., 1], parts[:, :, 1])
        label = who.expand(n, P, P)
        mean, log_s = outer(torch.cat([z, label], -1))[..., 0], scale(torch.cat([past, label], -1))[..., 0].clamp(-3, 2)
        fit = (w[:, None] * (log_s + 0.5 * ((x[:, :, 0] - mean) * torch.exp(-log_s)) ** 2)).sum() * n
        q = torch.sigmoid(logits)
        entropy = -(q * torch.log(q + 1e-9) + (1 - q) * torch.log(1 - q + 1e-9))
        cycle = torch.trace(torch.matrix_exp(q[..., 0] * allowed[..., 0])) - P
        loss = fit + ((sparsity * q - entropy) * allowed).sum() + min(step / 100, 10) * n * cycle
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (torch.sigmoid(logits).detach().numpy() > 0.5) & allowed.numpy()


METHODS = dict(pcmci_plus=pcmci_plus, j_pcmci_plus=j_pcmci_plus, lpcmci=lpcmci, pcmci_plus_gpdc=pcmci_plus_gpdc,
               invariant_prediction=invariant_prediction, dynotears=dynotears, rhino=rhino)


def compare(found, truth):
    hit = (found & truth).sum()
    return dict(precision=float(hit / found.sum()) if found.any() else 1.0, recall=float(hit / truth.sum()),
                distance=int((found ^ truth).sum()), load_edge=bool(found[LOAD_EDGE]))
