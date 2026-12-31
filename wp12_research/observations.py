"""From a visible prefix to arrays: which readings there are, when they were made, when they arrived, and their physical proxies.

Nothing here reads a label. A reading is one active view of one recording. Its proxies are a calibrated level (um) and three predicted
changes (200, 400, 800 s, um) beyond what present damage and context explain; both come from a frozen reader fitted on other tools.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import torch

from p14_common.contracts import ContractError, digest

from .smc import Timeline

HORIZONS = (200.0, 400.0, 800.0)  # s
META = ("log_duration", "age_s", "wall_age_s", "delay_passes", "duration_known", "age_known", "wall_age_known", "delay_known",
        "clipping", "missing", "blur", "saturation", "clipping_known", "missing_known", "blur_known", "saturation_known")
CONTENT = tuple(i for i, m in enumerate(META) if m.split("_known")[0] in ("clipping", "missing", "blur", "saturation"))  # measured on the recording itself, the rest tells of its delivery


@dataclass(frozen=True)
class Sources:
    """The sources of a data set in their registered order, which is also the order in which simultaneous readings are scored."""
    names: tuple
    families: tuple  # sources with one physical origin share a bias pair: a sentence made from the force signal shares its errors

    def index(self, name):
        return self.names.index(name)


SOURCES = dict(
    nonastreda=Sources(("force", "text_force", "tool_photo", "chip_photo", "text_chip", "work_photo", "text_work"), (0, 0, 1, 2, 2, 3, 3)),
    matwi=Sources(("force", "vibration", "sound", "text_series", "tool_photo"), (0, 1, 2, 0, 3)),
    nasa=Sources(("current", "vibration", "sound", "text_series"), (0, 1, 2, 0)),
    synthetic=Sources(("force", "text_force", "tool_photo", "text_photo"), (0, 0, 1, 1)))


@dataclass(frozen=True, eq=False)
class Events:
    """Readings of one tool as known at one cutoff, ordered by (origin, release, source)."""
    asset: str
    ids: tuple
    digests: tuple
    src: np.ndarray  # [E]
    begin: np.ndarray  # [E] position at which the interval starts
    at: np.ndarray  # [E] position of the origin's end
    release: np.ndarray  # [E] rank of the delivery group: readings of one group cannot see each other
    place: np.ndarray  # [E] device or block, -1 where unknown
    wall: np.ndarray  # [E] s, nan where unknown
    meta: np.ndarray  # [E, 16], raw units, nan where unknown
    s: np.ndarray  # [G+1] ks at every position; position 0 is the start
    context: np.ndarray  # [contexts]
    end_release: np.ndarray  # [G+1] release rank of the pass end at every position, -1 where a recording merely starts
    passes: np.ndarray  # [pass] position of every pass end
    unit: float = 1000.0  # exposure units per ks
    places: tuple = ()  # name behind every number in `place`

    @property
    def early(self):
        """Whether each reading had arrived when the forecast of its own position was made."""
        return self.release <= self.end_release[self.at]

    def without(self, sources):
        """(the same tool with the readings of some sources never made, which readings were kept)."""
        keep = ~np.isin(self.src, sources)
        cut = {k: tuple(v for v, ok in zip(getattr(self, k), keep) if ok) for k in ("ids", "digests")}
        return replace(self, **cut, **{k: getattr(self, k)[keep] for k in ("src", "begin", "at", "release", "place", "wall", "meta")}), keep

    def key(self, position):
        return tuple((self.ids[i], self.digests[i], int(self.release[i]), int(self.begin[i])) for i in np.flatnonzero(self.at == position))


def compile_events(prefix, sources, quality=None, context=(), per_ks=1000.0):
    """Arrays of a VisiblePrefix. quality: {event ID: (clipping, missing, blur, saturation)} with None where not measured; the values of the record otherwise."""
    clocks = prefix.clocks
    if not clocks:
        raise ContractError(f"{prefix.query.asset.key} has no pass end by its first query")
    ends = [c.acquisition.origin.end for c in clocks]
    if (np.diff(ends) < 0).any():
        raise ContractError("pass ends are not in order")
    s = [0.0, *ends]
    passes = np.arange(1, len(s))
    for t in sorted({r.acquisition.origin.start for r in prefix.active}):  # a recording may begin after an unrecorded gap
        if min(abs(t - v) for v in s) > 1e-6:
            i = sum(v < t for v in s)
            s.insert(i, t)
            passes = passes + (passes >= i)
    s = np.array(s) / per_ks
    orders = sorted({r.release.order for r in (*prefix.records, *clocks)})
    rank = {o: i for i, o in enumerate(orders)}
    walls = {round(e, 9): c.acquisition.acquired_at for c, e in zip(clocks, ends)}
    due = {c.release.order: i + 1 for i, c in enumerate(clocks)}

    def position(value):
        i = int(np.argmin(np.abs(s - value / per_ks)))
        if abs(s[i] - value / per_ks) > 1e-6:
            raise ContractError(f"a recording of {prefix.query.asset.key} ends where no pass ends")
        return i
    rows, places = [], {}
    for r in prefix.active:
        a = r.acquisition
        at, begin = position(a.origin.end), position(a.origin.start)
        arrived = next((i for o, i in sorted(due.items()) if o >= r.release.order), len(clocks))  # first pass end that could use it
        own = next(i + 1 for i, e in enumerate(ends) if abs(e - a.origin.end) < 1e-6)
        wall_age = None if a.acquired_at is None or walls.get(round(ends[arrived - 1], 9)) is None else max(0.0, walls[round(ends[arrived - 1], 9)] - a.acquired_at)
        q = (quality or {}).get(r.event_id) or (a.quality.clipped_share, a.quality.missing_share, a.quality.blur, a.quality.saturated_share)
        values = [np.log1p(a.origin.end - a.origin.start), max(0.0, ends[arrived - 1] - a.origin.end), wall_age, float(arrived - own)]
        meta = [np.nan if v is None else float(v) for v in values], [np.nan if v is None else float(v) for v in q]
        place = a.device or a.block
        rows.append(((at, rank[r.release.order], sources.index(a.modality), r.event_id),
                     dict(begin=begin, digest=a.payload_digest or "", place=-1 if place is None else places.setdefault(str(place), len(places)),
                          wall=np.nan if a.acquired_at is None else float(a.acquired_at), meta=[*meta[0], *(float(np.isfinite(v)) for v in meta[0]),
                                                                                                *meta[1], *(float(np.isfinite(v)) for v in meta[1])])))
    rows.sort(key=lambda r: r[0])
    col = lambda f, t: np.array([f(r) for r in rows], t)
    return Events(prefix.query.asset.key, tuple(r[0][3] for r in rows), tuple(r[1]["digest"] for r in rows), col(lambda r: r[0][2], int), col(lambda r: r[1]["begin"], int),
                  col(lambda r: r[0][0], int), col(lambda r: r[0][1], int), col(lambda r: r[1]["place"], int), col(lambda r: r[1]["wall"], float),
                  np.array([r[1]["meta"] for r in rows], float).reshape(-1, len(META)), s, np.asarray(context, float),
                  _at(len(s), passes, [rank[c.release.order] for c in clocks]), passes, places=tuple(places))


def _at(n, where, values):
    out = np.full(n, -1)
    out[where] = values
    return out


@dataclass
class Scaler:
    """Median and interquartile range of the metadata on training tools; unknown becomes zero, its flag says so."""
    center: np.ndarray = field(default_factory=lambda: np.zeros(len(META)))
    width: np.ndarray = field(default_factory=lambda: np.ones(len(META)))

    def fit(self, meta):
        x = np.asarray(meta, float)
        flags = np.array([m.endswith("_known") for m in META])
        with np.errstate(all="ignore"):
            q = np.array([np.nanquantile(c, [0.25, 0.5, 0.75]) if np.isfinite(c).any() else (0, 0, 0) for c in x.T])
        self.center = np.where(flags, 0.0, q[:, 1])
        self.width = np.where(flags, 1.0, np.maximum(q[:, 2] - q[:, 0], 1e-6))
        return self

    def __call__(self, meta):
        return np.clip(np.nan_to_num((np.asarray(meta, float) - self.center) / self.width, nan=0.0), -10, 10)  # a constant column has no width


@dataclass(frozen=True, eq=False)
class Proxies:
    """What the frozen reader says about each reading of one tool. z in um, sd its own spread, vector its label-free description."""
    z: np.ndarray  # [E, 4], nan where the reader gives nothing
    sd: np.ndarray  # [E, 4]
    vector: np.ndarray  # [E, D]

    def take(self, i):
        return Proxies(self.z[i], self.sd[i], self.vector[i])


def slots(events):
    """Per tool the place of every reading among those of its position."""
    out = []
    for e in events:
        count, own = {}, []
        for p in e.at:
            own.append(count.get(p, 0))
            count[p] = own[-1] + 1
        out.append(np.array(own, int))
    return out


def build_timeline(events, proxies, h_minus=None, h_plus=None, grades=None, dtype=torch.float64, device="cpu", key=""):
    """Timeline of several tools. h_minus, h_plus: [T, E, width] per reading. grades: per tool {position: um} (training and measured regime only)."""
    T, G, slot = len(events), max(len(e.s) for e in events), slots(events)
    R = max(1, *(int(v.max()) + 1 if len(v) else 1 for v in slot))
    s = np.stack([np.concatenate([e.s, np.full(G - len(e.s), e.s[-1])]) for e in events])
    z = np.full((T, G, R, 4), np.nan)
    src, early = np.zeros((T, G, R), int), np.zeros((T, G, R), bool)
    begin = np.tile(np.arange(G)[None, :, None], (T, 1, R))
    y = np.full((T, G), np.nan)
    width = next((h.shape[-1] for h in (h_minus, h_plus) if h is not None), 0)
    lo = None if h_minus is None else torch.zeros(T, G, R, width, dtype=dtype, device=device)
    hi = None if h_plus is None else torch.zeros(T, G, 1, width, dtype=dtype, device=device)
    for t, (e, p) in enumerate(zip(events, proxies)):
        if len(e.ids):
            i = (e.at, slot[t])
            z[t][i], src[t][i], begin[t][i], early[t][i] = p.z, e.src, e.begin, e.early
            at, sl = torch.as_tensor(e.at, device=device), torch.as_tensor(slot[t], device=device)
            if lo is not None:
                lo = lo.index_put((torch.full_like(at, t), at, sl), h_minus[t, :len(at)].to(dtype))
            if hi is not None:  # the proposal looks at the mean of everything fresh at a position
                n = torch.bincount(at, minlength=G).clamp_min(1).to(dtype)
                hi = hi.index_put((torch.full_like(at, t), at, torch.zeros_like(at)), h_plus[t, :len(at)].to(dtype) / n[at][:, None], accumulate=True)
        for k, v in ((grades or [{}] * T)[t]).items():
            y[t, k] = v
    f = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
    C = f(np.stack([np.tile(e.context, (G, 1)) for e in events])) if len(events[0].context) else torch.zeros(T, G, 0, dtype=dtype, device=device)
    read = lambda k: np.round(np.nan_to_num(proxies[0].z[events[0].at == k], nan=-1e6), 2).tolist()  # a circumstance may change what a recording is taken to say
    keys = tuple(digest([key, events[0].asset, k, float(events[0].s[k]), events[0].key(k), read(k)]) for k in range(len(events[0].s))) if T == 1 else ()
    return Timeline(f(s), C, torch.as_tensor(src, device=device), f(np.nan_to_num(z)), torch.as_tensor(np.isfinite(z), device=device), torch.as_tensor(begin, device=device),
                    torch.as_tensor(early, device=device), lo, hi, f(np.nan_to_num(y)), torch.as_tensor(np.isfinite(y), device=device), keys)


@dataclass
class Calibrator:
    """Per source: level = a + b * raw, change_j = c_j * raw_j, each with its out-of-tool spread. Fitted on out-of-fold predictions only."""
    table: dict = field(default_factory=dict)
    pooled: tuple = (0.0, 1.0, 10.0)
    floor: float = 1.0

    def fit(self, src, tool, raw, level, change, sources):
        """raw [n, 4] predictions; level [n], change [n, 3] targets with nan where missing. Every tool has equal weight."""
        for k, name in enumerate(sources.names):
            i = (src == k) & np.isfinite(raw[:, 0]) & np.isfinite(level)
            if len(np.unique(tool[i])) < 2:
                continue
            w = _equal(tool[i])
            A = np.stack([np.ones(i.sum()), raw[i, 0]], axis=1)
            # slope shrunk towards one, worth ten readings
            H = A.T @ (A * w[:, None]) * i.sum() + np.diag([1e-6, 10 * np.average(raw[i, 0] ** 2, weights=w)])
            a, b = np.linalg.solve(H, A.T @ (w * level[i]) * i.sum() + [0, 10 * np.average(raw[i, 0] ** 2, weights=w)])
            sd = [max(self.floor, np.sqrt(np.average((level[i] - a - b * raw[i, 0]) ** 2, weights=w)))]
            slopes = []
            for j in range(3):
                m = (src == k) & np.isfinite(raw[:, 1 + j]) & np.isfinite(change[:, j])
                if len(np.unique(tool[m])) < 2:
                    slopes.append(0.0)
                    sd.append(np.nan)
                    continue
                w, x, y = _equal(tool[m]), raw[m, 1 + j], change[m, j]
                v = np.average(x ** 2, weights=w)
                c = float(np.clip((np.average(x * y, weights=w) * m.sum()) / (v * m.sum() + 10 * v + 1e-9), 0, 1.5))  # shrunk to zero
                slopes.append(c)
                sd.append(max(self.floor, np.sqrt(np.average((y - c * x) ** 2, weights=w))))
            self.table[name] = dict(intercept=float(a), slope=float(b), changes=[float(c) for c in slopes], sd=[float(v) for v in sd], tools=int(len(np.unique(tool[i]))), readings=int(i.sum()))
        return self

    def __call__(self, src, raw, sources):
        z, sd = np.full((len(src), 4), np.nan), np.full((len(src), 4), np.nan)
        for k, name in enumerate(sources.names):
            i, c = src == k, self.table.get(name)
            if c is None or not i.any():
                continue
            z[i, 0] = c["intercept"] + c["slope"] * raw[i, 0]
            # the coordinate keeps the reader's own scale; the likelihood learns how much of it to believe
            z[i, 1:] = np.where(np.isfinite(c["sd"][1:]), raw[i, 1:], np.nan)
            sd[i] = c["sd"]
        return z, sd


def _equal(tool):
    """Weights that give every tool the same total and sum to one."""
    names, i = np.unique(tool, return_inverse=True)
    return 1 / (np.bincount(i)[i] * len(names))


@dataclass
class ChangeBaseline:
    """Expected change over each horizon from present damage and exposure alone: the comparison every progression claim must beat.

    Linear in (1, wear / 100, ks) for each horizon, by weighted least squares with a small ridge, on training tools with an out-of-tool
    estimate of the damage, so that the error of the reading at the start does not sit in both sides of the fit.
    """
    weights: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    sd: np.ndarray = field(default_factory=lambda: np.full(3, 10.0))
    apart: dict = field(default_factory=dict)  # {training tool: the same fit without it}

    def without(self, name):
        """For the targets of a training tool: b is cross-fitted (3.1), so that no tool's own future sets what counts as usual for it. A tool that took no
        part in the fit gets the one of all others, as a tool to be forecast does."""
        return self.apart.get(name, self)

    def fit(self, level, s, gap, change, tool, names=None):
        """level [n] um, s [n] ks, gap and change [n, 3] ks and um. The change is taken per nominal horizon by the ratio of the gaps. names: of the tools with the
        numbers `tool`; with them every one of these gets the fit without itself too."""
        for j, h in enumerate(HORIZONS):
            m = np.isfinite(change[:, j]) & np.isfinite(level)
            if m.sum() < 5:
                raise ContractError(f"no support for the {h:g} s horizon")
            A = np.stack([np.ones(m.sum()), level[m] / 100, s[m]], axis=1) * (gap[m, j] / (h / 1000))[:, None]
            w = _equal(tool[m])
            H = A.T @ (A * w[:, None]) + 1e-3 * np.eye(3)
            self.weights[j] = np.linalg.solve(H, A.T @ (w * change[m, j]))
            self.sd[j] = np.sqrt(np.average((change[m, j] - A @ self.weights[j]) ** 2, weights=w))
        for t in np.unique(tool) if names is not None else ():
            m = tool != t
            self.apart[names[int(t)]] = ChangeBaseline().fit(level[m], s[m], gap[m], change[m], tool[m])
        return self

    def __call__(self, W, s):
        """[..., 3] for wear in um and exposure in ks."""
        if torch.is_tensor(W):
            w = torch.as_tensor(self.weights, dtype=W.dtype, device=W.device)
            s = torch.as_tensor(s, dtype=W.dtype, device=W.device).expand(W.shape)
            return w[:, 0] + W[..., None] / 100 * w[:, 1] + s[..., None] * w[:, 2]
        W, s = np.asarray(W, float), np.asarray(s, float)
        return self.weights[:, 0] + W[..., None] / 100 * self.weights[:, 1] + s[..., None] * self.weights[:, 2]
