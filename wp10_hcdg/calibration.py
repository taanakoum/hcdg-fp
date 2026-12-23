"""From a head's proxy to a likelihood of wear (handbook section 5.5).

    z = a + b W + (persistent error of this tool) + error,   error ~ Student-t(5) x scale

Everything is estimated from proxies of fit tools by heads that never saw those tools. Errors that repeat from pass to
pass are not independent evidence; the likelihood is raised to the power (1 - r) / (1 + r), where r is the correlation
of consecutive errors. This makes the update a generalised one, not exact Bayes, and is reported as such.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import norm, qmc

from .heads import weights
from .numerics import student_t

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(7)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
STRUCTURES = ("single", "unit_offset", "unit_rate")
UNIT_SCENARIOS = 32
SCALES = np.geomspace(2, 60, 60)
PRIOR_SD, PRIOR_N = 5.0, 2.0  # a persistent error of 5 um counted as two more tools
FLAT = 0.05  # um per um; a proxy that responds less than this is not used


@dataclass(frozen=True)
class Calibration:
    intercept: float
    slope: float
    scale: float  # Student-t scale within a tool, um
    tool_sd: float  # persistent error between tools, um
    repeat: float  # correlation of consecutive errors
    tools: tuple  # the tools whose out-of-fold errors were used
    structure: str = "single"  # do units of a tool (e.g. cutting edges) differ by a constant, or in proportion?
    nu: float = 5.0  # degrees of freedom of the error law
    unit_sd: float = 0.0  # persistent difference between units of a tool: um, or a fraction of wear

    @property
    def power(self):
        return (1 - self.repeat) / (1 + self.repeat)

    @property
    def usable(self):
        return self.slope > FLAT

    @property
    def weights(self):
        """Prior weights of the persistent-error scenarios."""
        return WEIGHTS if self.structure == "single" else np.full(UNIT_SCENARIOS, 1 / UNIT_SCENARIOS)

    def loglik(self, z, wear, unit=0):
        """log p(z | wear) as [scenario, 1, wear]. unit: position of the unit among the tool's units."""
        if self.structure == "single":
            shift, factor = NODES * self.tool_sd, 1.0
        else:
            q = _unit_scenarios()
            shift, own = q[:, 0] * self.tool_sd, q[:, 1 + unit] * self.unit_sd
            if self.structure == "unit_offset":
                shift, factor = shift + own, 1.0
            else:
                factor = np.exp(own)[:, None]
        mean = self.intercept + self.slope * wear[None, :] * factor + shift[:, None]
        return self.power * student_t(z - mean, self.scale, self.nu)[:, None, :]

    def record(self):
        return asdict(self) | dict(power=self.power)


@lru_cache(maxsize=1)
def _unit_scenarios():
    """Fixed quasi-random standard normals: one column for the tool, four for its units."""
    return norm.ppf(qmc.Sobol(5, scramble=True, seed=0).random(UNIT_SCENARIOS))


def fit(z, y, tools, order, units=None, structure="single", nu=5.0, discount=True):
    """z: out-of-fold proxies; y: raw grades; order: position within each tool. Tools count equally."""
    z, y, tools, order = map(np.asarray, (z, y, tools, order))
    w = weights(tools)
    names = sorted(set(tools.tolist()))
    # slope from changes within tools, so differences between tools end up in tool_sd
    centre = {t: (z[tools == t].mean(), y[tools == t].mean()) for t in names}
    dz = z - np.array([centre[t][0] for t in tools])
    dy = y - np.array([centre[t][1] for t in tools])
    slope = float((w * dz * dy).sum() / max((w * dy * dy).sum(), 1e-12))
    e = z - slope * y
    level = np.array([e[tools == t].mean() for t in names])
    intercept = float(level.mean())
    tool_sd = float(np.sqrt((((level - intercept) ** 2).sum() + PRIOR_N * PRIOR_SD ** 2)
                            / (len(names) - 1 + PRIOR_N)))
    e = e - level[np.searchsorted(names, tools)]
    unit_sd = 0.0
    if structure != "single":
        # variance of unit means, less what the scatter within units would give by chance
        x = e if structure == "unit_offset" else e / np.maximum(slope * y, 1e-9)
        own, chance = [], []
        for key in sorted(set(zip(tools.tolist(), units))):
            m = np.array([k == key for k in zip(tools.tolist(), units)])
            if m.sum() > 2:
                own.append(x[m].mean())
                chance.append(x[m].var(ddof=1) / m.sum())
                e[m] -= x[m].mean() * (1 if structure == "unit_offset" else slope * y[m])
        unit_sd = float(np.sqrt(max(np.mean(np.square(own)) - np.mean(chance), 0)))
    scale = float(SCALES[np.argmax([(w * student_t(e, s, nu)).sum() for s in SCALES])])
    r = []
    for t in names:
        x = e[tools == t][np.argsort(order[tools == t])]
        if len(x) > 3 and x.std() > 0:
            r.append((x[1:] * x[:-1]).sum() / (x ** 2).sum())
    return Calibration(intercept, slope, scale, tool_sd, float(np.clip(np.mean(r) if r and discount else 0, 0, 0.95)),
                       tuple(names), structure, nu, unit_sd)


@dataclass(frozen=True)
class LifeCalibration:
    """Readings m of remaining life (ks) as one measurement of a tool's total life T.

    m - drift * exposure = intercept + slope T + (persistent error of the tool) + noise. The first two come from a
    regression over tools, so their uncertainty with few tools is part of the predictive scale.
    """
    intercept: float  # at mean life
    slope: float
    drift: float
    between: float  # variance of the persistent error
    noise: float  # variance of one reading within a tool
    repeat: float
    mean_life: float
    spread: float  # sum of squared deviations of life over the tools
    tools: int

    @property
    def usable(self):
        return self.slope > FLAT and self.tools > 3

    def estimate(self, m, s):
        """The total life (ks) at which the readings so far are most likely."""
        return self.mean_life + float(np.mean(m - self.drift * s) - self.intercept) / self.slope

    def loglik(self, m, s, life, leverage=0.0, flat=None):
        """log p(all readings so far | total life), up to a constant. life: ks, any shape.

        leverage: of the readings in their ridge; adds the variance of extrapolating with it (D-089). flat: (weight,
        density) of a tool to which the relation does not apply; bounds how strongly other evidence can be overruled.
        """
        life = np.asarray(life, float)
        n = len(m) * (1 - self.repeat) / (1 + self.repeat)
        d = life - self.mean_life
        scale = np.sqrt(self.between * (1 + (1 + leverage) / self.tools + d ** 2 / self.spread) + self.noise / max(n, 1e-9))
        log = student_t(np.mean(m - self.drift * s) - self.intercept - self.slope * d, scale, self.tools - 2)
        return log if flat is None else np.logaddexp(np.log1p(-flat[0]) + log, np.log(flat[0] * flat[1]))


def fit_life(m, s, life):
    """m, s: lists with one array per left-out tool; life: total life of each tool. All in ks."""
    use = [i for i in range(len(m)) if len(m[i]) > 1]
    m, s, life = [m[i] for i in use], [s[i] for i in use], np.array([life[i] for i in use])
    n = len(use)
    if n < 4:
        return LifeCalibration(0, 0, 0, 1, 1, 0, 0, 1, n)
    w = [1 / len(x) for x in m]
    drift = float(sum(v * ((a - a.mean()) * (b - b.mean())).sum() for v, a, b in zip(w, m, s))
                  / sum(v * ((b - b.mean()) ** 2).sum() for v, b in zip(w, s)))
    level = np.array([(a - drift * b).mean() for a, b in zip(m, s)])
    d = life - life.mean()
    slope = float(d @ level / (d @ d))
    between = float(((level - level.mean() - slope * d) ** 2).sum() / (n - 2))
    e = [a - drift * b - c for a, b, c in zip(m, s, level)]
    noise = float(np.mean([np.mean(x ** 2) for x in e]))
    r = [float((x[1:] * x[:-1]).sum() / (x ** 2).sum()) for x in e if len(x) > 3]
    return LifeCalibration(float(level.mean()), slope, drift, between, noise,
                           float(np.clip(np.mean(r) if r else 0, 0, 0.95)), float(life.mean()), float(d @ d), n)
