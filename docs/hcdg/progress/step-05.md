# Step 5: wear process and first passage

**Built**
- `wp10_hcdg/numerics.py`: mean-preserving transition kernel, forward and backward steps, Student-t densities.
- `wp10_hcdg/dynamics.py`: Gamma process with a tool-specific rate; prior fitted on raw grades and averaged over its
  hyperparameters. Each tool gives one likelihood table, so a fold only combines its own fit tools.
- `wp10_hcdg/survival.py`: probability of not having reached the limit, quantiles, interval and censoring likelihoods.
- `wp10_hcdg/filter.py`: the forward pass only. Lineage and replay come in step 8.

**Gate G1: numerical part passed.** Delayed replay is tested in step 8.

| Check | Result | Limit |
|---|---|---|
| Section 23 survival value | 0.467204 | 0.467204 |
| Section 23 grid table, all four spacings | matches to 2e-6 | – |
| Worst survival change, 0.5 um against 0.25 um | 0.70% | 1% |
| Median remaining-life change, same grids | 2.3 s at most | 10 s |
| Survival against 200,000 simulated tools | within 0.006 | 0.006 |
| Simulated population of 12 tools | median rate, spread and start recovered | test bounds |

Convergence was measured on 16 queries of 3 tools with real exposure schedules, for c = 1 and 1.5 and dispersion 0.02
and 0.2 (`results/step-05-convergence.json`). A dispersion below 0.02 is not covered.

**Problem found:** a wear node exactly at 110 um was counted as fully crossed. That left up to 1.7% error at 0.5 um.
Such a node is now half below the limit, as in the handbook's own check. The earlier numbers are in
`results/step-05-convergence-strict-limit.json`.

**Checked against the plan, task and handbook:** see `COMPLIANCE.md`. Particle filtering was not needed.
