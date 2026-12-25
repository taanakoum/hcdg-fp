"""Who may be fitted on, who is forecast, and who must not be looked at. The unit is always the physical asset."""

from dataclasses import dataclass

from .contracts import Asset, ContractError, digest, plain

ROLES = ("outer", "inner", "registered_inner", "nested", "development", "transfer", "prospective")


@dataclass(frozen=True)
class FitScope:
    """The assets a fit may read labels and statistics of. `sealed`: assets whose outcomes nobody may read here."""
    role: str
    fit: tuple  # Assets
    predict: tuple
    sealed: tuple = ()
    fold: int | None = None

    def __post_init__(self):
        p = []
        if self.role not in ROLES:
            p.append(f"unknown role {self.role!r}")
        for name in ("fit", "predict", "sealed"):
            v = getattr(self, name)
            if len(set(v)) != len(v):
                p.append(f"an asset is listed twice in {name}")
        both = {a.key for a in self.fit} & {a.key for a in (*self.predict, *self.sealed)}
        if both:
            p.append(f"fitted and held out at once: {sorted(both)}")
        if not self.fit:
            p.append("nothing to fit on")
        if p:
            raise ContractError(p)

    @property
    def digest(self):
        """Part of every cache key and checkpoint of something learned."""
        return digest(dict(role=self.role, fit=sorted(a.key for a in self.fit)))

    def allows(self, asset):
        return asset in self.fit

    def nested(self, held=1):
        """Training-only cross-fitting: each fit asset is held out once. Never touches predict or sealed assets."""
        if len(self.fit) < held + 1:
            raise ContractError("too few assets to nest")
        parts = [self.fit[i:i + held] for i in range(0, len(self.fit), held)]
        return [FitScope("nested", tuple(a for a in self.fit if a not in part), tuple(part), (*self.predict, *self.sealed), self.fold)
                for part in parts]


def limit(scope, assets):
    """Refuse a fit that is about to use an asset outside its scope."""
    out = sorted(a.key for a in set(assets) if not scope.allows(a))
    if out:
        raise ContractError([f"{k} is not a training asset of this fit" for k in out])


def split_manifest(scopes, records, note=""):
    """Every split with all events of its assets, raw and derived. A payload may not sit on both sides."""
    by_asset = {}
    for r in records:
        by_asset.setdefault(r.acquisition.asset, []).append(r)
    rows = []
    for s in scopes:
        missing = [a.key for a in (*s.fit, *s.predict) if a not in by_asset]
        if missing:
            raise ContractError([f"no events of {k}" for k in missing])
        payloads = {side: {r.acquisition.payload_digest for a in getattr(s, side) for r in by_asset[a]
                           if r.acquisition.payload_digest and r.acquisition.view == "raw"} for side in ("fit", "predict")}
        shared = payloads["fit"] & payloads["predict"]
        if shared:
            raise ContractError([f"payload {d} is on both sides of a split" for d in sorted(shared)])
        rows.append(dict(plain(s), scope_digest=s.digest, fit_events=sum(len(by_asset[a]) for a in s.fit),
                         predict_events=sum(len(by_asset[a]) for a in s.predict)))
    assets = [dict(asset=a.key, events=len(v), derived=sum(r.acquisition.view in ("clause", "numeric_proxy") for r in v),
                   digest=digest(sorted(v, key=lambda r: r.event_id))) for a, v in sorted(by_asset.items(), key=lambda kv: kv[0].key)]
    out = dict(kind="split_manifest", note=note, assets=assets, splits=rows)
    return dict(out, digest=digest(out))


def support_draws(assets, sizes, draws, rng, evaluation):
    """Reference sets of growing size from a target data set, without replacement inside a draw. The evaluation assets are the same for
    every size and method. A size that the pool cannot give is reported, not shrunk."""
    pool = [a for a in assets if a not in evaluation]
    out = []
    for d in range(draws):
        order = [pool[i] for i in rng.permutation(len(pool))]
        out += [dict(draw=d, size=n, assets=tuple(order[:n]) if n <= len(pool) else None, supported=n <= len(pool)) for n in sizes]
    return out


def asset(key):
    """Asset of a key such as 'nonastreda/T3'."""
    return Asset(key.split("/", 1)[0], key)
