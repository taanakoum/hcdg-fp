"""What other datasets say about a new one (D-084).

    theta_d ~ N(m, diag(S^2)),  m ~ N(PRIOR_MEAN, PRIOR_SD^2),  S ~ half-normal(PRIOR_SD / 2)

A source dataset enters as a Gaussian summary of its likelihood: the precision and mean that turn the wide prior into its
posterior. A new dataset is therefore added by one fit, without touching the others.
"""

import numpy as np

from .model import D, PRIOR_MEAN, PRIOR_SD


def message(theta):
    """Likelihood of one dataset as (precision, precision times mean), from its particles under the wide prior."""
    prior = np.diag(PRIOR_SD ** -2)
    post = np.linalg.inv(np.cov(theta.T) + 1e-9 * np.eye(D))
    value, vector = np.linalg.eigh((post - prior + (post - prior).T) / 2)
    precision = (vector * np.maximum(value, 0)) @ vector.T  # a dataset cannot take information away
    return precision, (precision + prior) @ theta.mean(axis=0) - prior @ PRIOR_MEAN


class Population:
    """Prior for a new dataset, as a mixture over draws of (m, S)."""

    def __init__(self, messages, rng, draws=300, thin=10, warmup=500):
        s_nodes = np.geomspace(0.02, 2.0, 60) * PRIOR_SD[:, None]  # [parameter, node]
        s_prior = -0.5 * (s_nodes / (PRIOR_SD[:, None] / 2)) ** 2 + np.log(s_nodes)
        m, s, k, keep = PRIOR_MEAN.copy(), PRIOR_SD / 2, len(messages), []
        theta = np.zeros((k, D))
        for step in range(warmup + draws * thin):
            for d, (a, b) in enumerate(messages):
                root = np.linalg.cholesky(np.linalg.inv(a + np.diag(s ** -2)))
                theta[d] = root @ (root.T @ (b + m / s ** 2) + rng.standard_normal(D))
            var = 1 / (PRIOR_SD ** -2 + k / s ** 2)
            m = var * (PRIOR_MEAN / PRIOR_SD ** 2 + theta.sum(axis=0) / s ** 2) + np.sqrt(var) * rng.standard_normal(D)
            lp = s_prior - k * np.log(s_nodes) - 0.5 * ((theta - m) ** 2).sum(axis=0)[:, None] / s_nodes ** 2
            s = s_nodes[np.arange(D), (lp + rng.gumbel(size=lp.shape)).argmax(axis=1)]
            if step >= warmup and (step - warmup) % thin == 0:
                keep.append((m, s))
        self.m, self.s = np.array([x[0] for x in keep]), np.array([x[1] for x in keep])

    def sample(self, rng, n):
        i = rng.integers(len(self.m), size=n)
        return self.m[i] + self.s[i] * rng.standard_normal((n, D))

    def log(self, theta):
        lp = -0.5 * (((theta[:, None] - self.m) / self.s) ** 2).sum(axis=2) - np.log(self.s).sum(axis=1)
        return np.logaddexp.reduce(lp, axis=1) - np.log(len(self.m))
