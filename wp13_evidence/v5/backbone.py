"""History encoders of V5: attention whose bias knows how far apart two observations lie in exposure and in release time, a neural CDE, and the
release-order transformer of V3 at the same width.

All of them keep the interface of `wp13_evidence.backbone.Backbone`, so pretraining, summaries and paired views work unchanged. A release group sees itself
and what came before; an extension of a prefix gives the same numbers as an independent pass over prefix and extension.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..backbone import CLOCK, Backbone, Context, clock_features
from ..encoders import Block, CrossBlock
from ..packing import META, PAD
from ..queries import BINS
from ..registry import CONTEXT, QUERY_TYPES, TASKS, UNITS
from .evidence_graph import precise
from .views import told

HISTORIES = ("continuous", "release", "cde")


class TimeCode(nn.Module):
    """Acquisition age, release age, exposure and horizon: 4 x 10 -> 128 -> d. A clock that is unknown shows only its missing bit. Units keep an own offset, zero
    at the start: a clock that counts samples was scaled on training assets and is still not a second."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * CLOCK, 128), nn.GELU(), nn.Linear(128, dim))
        self.unit = nn.Parameter(torch.zeros(len(UNITS), dim))

    def forward(self, value, known, unit):
        """value, known [..., 4], unit [...]"""
        x = clock_features(value, known).flatten(-2)
        return self.net(x.to(self.unit.dtype)) + self.unit[unit]


class GapBias(nn.Module):
    """One number per head from the gaps in exposure and release time: 20 -> 64 -> 8. Zero at the start."""

    def __init__(self, heads):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * CLOCK, 64), nn.GELU(), nn.Linear(64, heads))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, gaps):
        """[..., Q, K, 20] -> [..., heads, Q, K]"""
        return self.net(gaps).movedim(-1, -3)


def gaps(time_a, known_a, time_b, known_b):
    """[..., Q, K, 20] from clocks [..., Q, 2] and [..., K, 2]: absolute differences, unknown where one of the two is"""
    d = (time_a[..., :, None, :] - time_b[..., None, :, :]).abs()
    k = known_a[..., :, None, :] & known_b[..., None, :, :]
    return clock_features(d, k).flatten(-2)


class TimeBlock(Block):
    def __init__(self, dim, heads, expansion, dropout):
        super().__init__(dim, heads, expansion, dropout)
        self.bias = GapBias(heads)

    def attend(self, x, k, v, allowed, gap=None, slots=1):
        """allowed [B, Q, K]; gap [B, Eq, Ek, 20] between events, repeated over the slots of an event"""
        bias = self.bias(gap.to(x.dtype))
        bias = bias.repeat_interleave(slots, -1).repeat_interleave(slots, -2) if slots > 1 else bias
        bias = F.pad(bias, (k.shape[-2] - bias.shape[-1], 0, x.shape[1] - bias.shape[-2], 0))  # the start token has no clock
        mask = bias.to(x.dtype).masked_fill(~allowed[:, None], float("-inf"))
        y = F.scaled_dot_product_attention(self.split(self.q(self.norm(x))), k, v, mask, self.dropout if self.training else 0.0)
        x = x + F.dropout(self.out(y.transpose(-3, -2).flatten(-2)), self.dropout, self.training)
        return x + self.ff(x)


class History(Backbone):
    def __init__(self, dims, dim=384, heads=8, layers=8, expansion=1536, slots=4, dropout=0.1, native=None, checkpointing=False, inputs="full", history="continuous"):
        if history not in HISTORIES:
            raise ValueError(f"unknown history encoder {history!r}")
        super().__init__(dims, dim, heads, layers if history == "release" else 0, expansion, slots, dropout, native, checkpointing, inputs)
        self.history = history
        if history != "release":
            del self.clocks
            self.time = TimeCode(dim)
        if history == "continuous":
            self.blocks = nn.ModuleList(TimeBlock(dim, heads, expansion, dropout) for _ in range(layers))
        elif history == "cde":
            self.cde = CDE(dim)
            del self.start  # the state of the equation has a start of its own; the token would never be read
            self.register_buffer("start", torch.zeros(dim))

    # tokens of one event

    def event_tokens(self, batch, local):
        batch = told(batch, self.inputs)
        if self.history == "release":
            return super().event_tokens(batch, local)
        v, some = len(local.tokens), local.mask.any(1)
        x = self.empty.expand(v, self.slots, -1)
        if self.inputs in ("full", "content", "no_exposure") and bool(some.any()):
            q = (self.queries + 0).expand(int(some.sum()), -1, -1)
            x = x.masked_scatter(some[:, None, None], self.gather(q, local.tokens[some], local.mask[some][:, None].expand(-1, self.slots, -1)).to(x.dtype))
        if self.inputs in ("full", "clock", "no_exposure"):
            value, known = self._four(batch)
            x = x + self.time(value, known, batch.ev_unit)[:, None]
        if self.inputs in ("full", "metadata", "no_exposure"):
            x = x + (self.meta(batch.ev_meta) + self.settings(batch.ev_context))[:, None]
        return x + self.slot

    def _four(self, batch):
        """[V, 4]: age at release, release clock, exposure, no horizon"""
        t, k = batch.ev_time[:, [2, 1, 0]], batch.ev_known[:, [2, 1, 0]].clone()
        if self.inputs == "no_exposure":
            k[:, 2] = False
        return torch.cat([t, torch.zeros_like(t[:, :1])], 1), torch.cat([k, torch.zeros_like(k[:, :1])], 1)

    def clock(self, batch, at):
        """Exposure and release time [..., 2] of the events `at`, and whether each is known"""
        k = batch.ev_known[at.clamp(min=0)][..., :2] & (at >= 0)[..., None]
        if self.inputs in ("content", "metadata", "no_exposure"):
            k = k & torch.tensor([False, self.inputs == "no_exposure"], device=k.device)
        return batch.ev_time[at.clamp(min=0)][..., :2], k

    def forward(self, batch, local=None):
        if self.history == "release":
            return super().forward(batch, local)
        local = self.local(batch) if local is None else local
        events = self.event_tokens(batch, local)
        x, group = self.rows(batch, events)
        time, known = self.clock(batch, batch.row_event)
        if self.history == "cde":
            x, cache = self.cde.run(self, batch, x, time, known)
            return Context(local, events, self.norm(x), group, cache)
        allowed = (group[:, None, :] <= group[:, :, None]) & (group[:, None, :] != PAD) | (group[:, None, :] == -1)
        gap, cache = gaps(time, known, time, known), []
        for b in self.blocks:
            k, v = b.keys(x)
            cache.append((k, v))
            x = checkpoint(b.attend, x, k, v, allowed, gap, self.slots, use_reentrant=False) if self.checkpointing and self.training else b.attend(x, k, v, allowed, gap, self.slots)
        return Context(local, events, self.norm(x), group, (cache, time, known))

    def extend(self, context, row, before, events, mask, clock=None):
        """clock: (time, known) [S, E, 2] of the new events; needed by the encoders that know time"""
        if self.history == "release":
            return super().extend(context, row, before, events, mask)
        if clock is None:
            raise ValueError("a continuous history needs the clocks of what is added")
        s, e = mask.shape
        if self.history == "cde":
            return self.norm(self.cde.extend(self, context, row, before, events, mask, clock)).reshape(s, e, self.slots, -1)
        cache, time, known = context.cache
        x, m = events.flatten(1, 2), mask.repeat_interleave(self.slots, 1)
        past = context.group[row] < before[:, None]
        own = m[:, None].expand(-1, m.shape[1], -1) | torch.eye(m.shape[1], dtype=torch.bool, device=m.device)
        allowed = torch.cat([past[:, None].expand(-1, m.shape[1], -1), own], -1)
        gap = torch.cat([gaps(*clock, time[row], known[row]), gaps(*clock, *clock)], -2)
        for b, (k, v) in zip(self.blocks, cache):
            ok, ov = b.keys(x)
            x = self._extended(b, x, torch.cat([k[row], ok], -2), torch.cat([v[row], ov], -2), allowed, gap)
        return self.norm(x).reshape(s, e, self.slots, -1)

    def _extended(self, b, x, k, v, allowed, gap):
        """Keys: start token, slots of the older events, slots of the new ones. Every one of them but the start has a gap."""
        return checkpoint(b.attend, x, k, v, allowed, gap, self.slots, use_reentrant=False) if self.checkpointing and self.training else b.attend(x, k, v, allowed, gap, self.slots)


class CDE(nn.Module):
    """dz = f(z) dX over a rectilinear path: the clocks move first while the content holds, then the content jumps. A release group is one knot, so
    recordings that arrive together commute. 32 content channels and two clocks, 128 states, field 128 -> 256 -> 128 x 34, RK4 with four steps per segment."""

    CHANNELS, STATE, STEPS, UNIT = 32, 128, 4, 1000.0

    def __init__(self, dim):
        super().__init__()
        self.compress = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, self.CHANNELS), nn.Tanh())
        self.start = nn.Parameter(torch.randn(self.STATE) * 0.02)
        self.first, self.field = nn.Linear(self.STATE, 256), nn.Linear(256, self.STATE * (self.CHANNELS + 2))
        self.out = nn.Linear(self.STATE, dim)

    def slope(self, z, dx):
        return torch.einsum("bsc,bc->bs", torch.tanh(self.field(F.gelu(self.first(z)))).unflatten(-1, (self.STATE, -1)), dx)

    def segment(self, z, dx):
        """The control moves by dx in a straight line. Without movement nothing changes."""
        d = dx / self.STEPS
        for _ in range(self.STEPS):
            a = self.slope(z, d)
            b = self.slope(z + a / 2, d)
            c = self.slope(z + b / 2, d)
            z = z + (a + 2 * b + 2 * c + self.slope(z + c, d)) / 6
        return z

    @precise
    def knot(self, z, x, c, new_x, new_c):
        """One release group: time passes, then content arrives. An integral is never taken in mixed precision."""
        clocks, content = torch.zeros_like(x), torch.zeros_like(c)
        z = self.segment(z, torch.cat([clocks, new_c - c], -1))
        return self.segment(z, torch.cat([new_x - x, content], -1))

    def run(self, net, batch, tokens, time, known):
        """tokens [N, 1 + s E, d]. Returns the tokens with the state after their group, and what an extension starts from."""
        s, group = net.slots, batch.row_group
        content = tokens[:, 1:].unflatten(1, (-1, s)).mean(2)
        steps = [sorted(set(g for g in row if g != PAD)) for row in group.tolist()]
        most, n = max([len(v) for v in steps] + [1]), len(group)
        z = self.start.expand(n, -1)
        x, c = tokens.new_zeros(n, self.CHANNELS), tokens.new_zeros(n, 2)
        states, contents, clocks = [z], [x], [c]
        knots = torch.tensor([v + [PAD] * (most - len(v)) for v in steps], device=group.device)
        for k in range(most):
            at = (group == knots[:, k:k + 1]) & (knots[:, k:k + 1] != PAD)
            new_x, new_c = self.control(content, at, time, known, x, c)
            z = self.knot(z, x, c, new_x, new_c)
            x, c = new_x, new_c
            states.append(z), contents.append(x), clocks.append(c)
        z = torch.stack(states, 1)  # [N, G + 1, 128]
        where = (group[:, :, None] == knots[:, None]).to(torch.int64).argmax(-1) + 1
        per_event = z.gather(1, where[..., None].expand(-1, -1, self.STATE)) * (group != PAD)[..., None]
        body = self.out(per_event).repeat_interleave(s, 1) + net.slot.repeat(group.shape[1], 1)
        return torch.cat([self.out(z[:, :1]), body], 1), (z, torch.stack(contents, 1), torch.stack(clocks, 1), knots)

    def control(self, content, at, time, known, x, c):
        """Mean content and latest known clock of the events `at` [B, E]; without events the control stays where it was"""
        w = at[..., None].to(content.dtype)
        some = at.any(1, keepdim=True)
        new_x = torch.where(some, self.compress((content * w).sum(1) / w.sum(1).clamp(min=1)), x)
        ok = at[..., None] & known
        t = torch.where(ok, time / self.UNIT, torch.full_like(time, float("-inf"))).amax(1).to(c.dtype)
        return new_x, torch.where(ok.any(1), torch.maximum(t, c), c)

    def extend(self, net, context, row, before, events, mask, clock):
        z, x, c, knots = context.cache
        last = (knots[row] < before[:, None]).sum(1)  # number of older groups = index of the state after them
        pick = lambda v: v[row, last]
        a, b, d = pick(z), pick(x), pick(c)
        new_x, new_c = self.control(events.mean(2), mask, clock[0], clock[1], b, d)
        return self.out(self.knot(a, b, d, new_x, new_c))[:, None].expand(-1, mask.shape[1] * net.slots, -1) + net.slot.repeat(mask.shape[1], 1)


class Ask(nn.Module):
    """What is asked: type, endpoint, horizon and the clocks at the query -> vector, then the first decoder block reads the common prefix. Horizons may differ
    from query to query."""

    def __init__(self, dim, heads, expansion, dropout, inputs="full"):
        super().__init__()
        self.inputs = inputs
        self.kind, self.endpoint, self.time = nn.Embedding(len(QUERY_TYPES), dim), nn.Embedding(len(TASKS), dim), TimeCode(dim)
        for e in (self.kind, self.endpoint):
            nn.init.normal_(e.weight, std=0.02)
        self.settings, self.read = nn.Linear(2 * len(CONTEXT), dim), CrossBlock(dim, heads, expansion, dropout)

    def forward(self, batch, context, kinds, endpoints, horizon):
        """kinds, endpoints [A] indices, horizon [Q, A] seconds with NaN for none -> [Q, A, d]. Reads nothing of the reveal."""
        n, a = horizon.shape
        clocks, known = batch.q_time[:, [2, 1, 0]], batch.q_known[:, [2, 1, 0]].clone()  # since the last recording, release clock, exposure now
        if self.inputs == "no_exposure":
            known[:, 2] = False
        if self.inputs in ("content", "metadata"):
            known[:] = False
        value = torch.cat([clocks[:, None].expand(-1, a, -1), torch.nan_to_num(horizon)[..., None]], -1)
        ok = torch.cat([known[:, None].expand(-1, a, -1), torch.isfinite(horizon)[..., None]], -1)
        x = self.kind(kinds) + self.endpoint(endpoints) + self.time(value, ok, batch.q_unit[:, None].expand(-1, a))
        if self.inputs in ("full", "metadata", "no_exposure"):
            x = x + self.settings(batch.q_context)[:, None]
        see = context.group[batch.q_row] < batch.q_group[:, None]  # the start token is always seen
        return self.read(x, context.tokens[batch.q_row], see[:, None].expand(-1, a, -1))


assert BINS == 256 and META == 16
