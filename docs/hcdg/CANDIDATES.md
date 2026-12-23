# Step 9 candidate register

The owner asked on 23 December 2026 that every graph and algorithm of the handbook be tested in step 9. Each row gets a
result or a reason; no row is removed. Rules: inner splits only, one seed for learned models, D-045 decides what enters
the forecast model. "Simulation only" is the handbook's own limit for that method (9.2 e).

## Graphs

| ID | Item | Handbook | How it is tested | Status |
|---|---|---|---|---|
| G-1 | G_phys, assumed physical graph | 3.1 | The model itself; compared against exposure-only and against its variants G1-G3 | in use |
| G-2 | G_src, which data derives from which source | 3.2 | Five fixtures of section 21, outage study; without it, evidence is counted twice | in use |
| G-3 | G_inf, factor graph of the inference | 3.3 | Event-by-event result equals the batch result; no discount and duplicate-counting ablations | in use |
| G-4 | G0, wear and rate | 9.2 a | Reference | in use |
| G-5 | G1, load changes the force reading only | 9.2 a | Force as a wear reading next to the photos | tested, not admitted: 614 s against 606 s (`results/step-09-sensors.json`) |
| G-6 | G2, load drives later wear | 9.2 a | Force as evidence on the wear rate, through remaining life | **admitted**: 388 s against 606 s; exchanging force between tools never matches it, 0 of 200 (D-052, D-056) |
| G-7 | G3, feedback wear - load - wear | 9.2 a | Wear speeds itself up: Gamma process on a transformed wear scale | tested, not admitted: 388-394 s against 388 s (`results/step-09-structure.json`) |
| G-8 | G_disc, learned graph | 9.2, 9.3 | Stable edges of the methods below, used as parents of the wear rate | tested: no method passed the screen, so it adds no edge; the edges proposed anyway gave no gain (D-059 c, D-064) |
| G-9 | G_NN, fixed-topology neural graph | 9.2 d | Same inputs and similar parameter count as G_disc | tested, not admitted: 446 s against 388 s (`results/step-09-life.json`) |
| G-10 | End-to-end diagram | 3.4 | Every box is a module; checked in the release documentation | done: every box has its module (`progress/step-10.md`) |

## Causal discovery

| ID | Method | How it is tested | Status |
|---|---|---|---|
| D-1 | Comparison of G0-G3 | Forecast scores on the inner splits | done: G2 wins; G1 and G3 bring nothing (D-052, D-072) |
| D-2 | PCMCI+ | Simulation at the real sample size, then fit tools; partial correlation first | screen failed: precision 1.0, recall 0.33-0.43. Real tools: only persistence |
| D-3 | J-PCMCI+ | Same, with tools as contexts | screen failed: same result as PCMCI+ in nearly every run (D-065) |
| D-4 | LPCMCI | Same, allowing hidden causes | screen failed (precision 0.60-0.75), though it finds a true load edge most reliably: 83-97%, false alarms 2-7%. Real tools: no load edge (D-064) |
| D-5 | GPDC test | Only where the simulation shows enough power | run in the simulation and on the real tools; no better than partial correlation (`results/step-09-discovery-simulation.json`) |
| D-6 | Invariant causal prediction | Parents of the wear increment that are stable over tools | screen failed; on the real tools the only stable parent of wear is earlier wear (`results/step-09-discovery-real.json`) |
| D-7 | DYNOTEARS | Linear lagged graph with acyclicity penalty | screen failed: precision 0.6-0.7 (D-064) |
| D-8 | Rhino | Nonlinear counterpart, one seed | screen failed; alone in linking the high-frequency share to later wear, 9 of 10 runs (D-067) |
| D-9 | TDRL | Simulation only | simulated: 0.66-0.73 at our sample size, 0.81-0.97 at 10,000 runs; 0.9 needed (D-066) |
| D-10 | LEAP | Simulation only | simulated: 0.71-0.81 at our sample size, 0.94-0.99 at 10,000 runs (D-066) |
| D-11 | Multi-view representation learning | Simulation only | simulated: recovers the shared cause, but only with noise-free views and a truly separate private cause (D-066) |
| D-12 | Sparsity principle | Simulation only | simulated: 0.66-0.80 at both sizes (D-066) |

## Inference and numerics

| ID | Item | Where | Evidence | Status |
|---|---|---|---|---|
| N-1 | Grid Bayesian filter | `filter.py` | Linear probabilities with log-scale evidence, compared with a full log-space reference | in use: largest probability difference from the log-space reference 4e-15 (`results/step-09-filters.json`) |
| N-2 | Moment-preserving projection | `numerics.increment_kernel` | `test_kernel_keeps_mass_and_mean`, `test_handbook_grid_values` | in use |
| N-3 | FFT propagation with overflow mass | `numerics.Transition` | `test_mass_beyond_the_grid_is_kept_in_the_top_node` | in use |
| N-4 | Fixed Sobol draws for persistent offsets | `calibration.py` | Tested as unit offsets in step 7 (no gain); the tool error uses 7 Gauss-Hermite nodes instead | done |
| N-5 | Sequential Monte Carlo fallback | - | Effective sample size, systematic resampling, resample-move, 500/2000/8000 particles, against the grid | tested, kept as a checked fallback: 40, 17 and 14 s from the grid at 500, 2000 and 8000 particles; the grid is faster (D-069) |
| N-6 | First passage by the incomplete Gamma function | `survival.py` | `test_handbook_survival_value`, simulation check | in use |
| N-7 | Quantiles by inverting the distribution | `survival.summary` | `test_summary_of_a_known_distribution` | in use |
| N-8 | Log-difference likelihood for intervals and censoring | `survival.log_interval` | `test_interval_and_censoring_likelihoods` | in use for tests; no censored tool here |
| N-9 | Provenance resolver, 8 rules, replay | `lineage.py`, `filter.Replay` | `tests/test_hcdg_lineage.py`, `tests/test_hcdg_filter.py` | in use |
| N-10 | Multivariate Student-t by Cholesky | `numerics.multivariate_t` | `test_student_t_matches_scipy`; joint factor of the surface and tool-photo heads | tested, not admitted: 358 s against 363 s for two separate factors (`results/step-09-joint.json`) |

## Results outside the owner's list

| Candidate | Log score | Mean MAE (s) | Decision |
|---|---:|---:|---|
| Main model of step 8 | 3.980 | 606 | reference |
| + tool photo as a second wear reading | 4.015 | 547 | combined with force below |
| + force as a second wear reading (G1) | 4.075 | 614 | no |
| Small network, mean of 3 seeds | 3.954 | 605 | no |
| Ridge with the network's inputs | 3.963 | 597 | no |
| Token adapters, mean of 3 seeds | 4.049 | 644 | no; the variants that build on them were not run (D-057) |
| Direct regression: chip+work and force | 3.84 | 463 | comparator, and the reason to test G2 |
| + force on total life (G2) | 3.71 | 388 | admitted |
| + force on total life + tool photo | 3.73 | 363 | admitted by the overall rule, and by five of ten folds on their own data |
| Force averaged over one run | 3.77 | 431 | no |
| Copies of the main head for a lost photo | - | - | chosen for outages (D-075) |
