# Amendment 1 to Project B V3: predictive evidence that is decomposed, timed, relational and transferable

**Registered 26 December 2026, before any model of this track was fitted or scored on real data.** Requested by the owner on 25 December 2026.
V3 (task file, section 8 §3 and section 9) stays fully implemented and is the control. The model below is the candidate.

Working name of the candidate in code and tables: **evidence field**.

## 1. Why V3 alone can teach the wrong thing

V3 learns the signed gain `g_m = l(y, q-) - l(y, q+)` of a teacher, where `q-` and `q+` are its forecasts without and with source m.

Let `p-`, `p+` be the true conditional laws of the target Y given the history H, and given H and the source value X_m. For the log score:

1. If the forecasts are the true laws, `E[g | H] = I(Y; X_m | H) >= 0` and `E[g | H, X_m] = KL(p+ || p-) >= 0`.
2. For any forecasts, `E[g | H, X_m] = KL(p+ || q-) - KL(p+ || q+)`.

So a negative *expected* gain never shows that a source is harmful in itself. It shows that this forecaster uses it badly: misspecification, poor calibration,
shift, too little data or a biased fit. (A single *realized* gain can be negative even for a perfect forecaster.) A router trained on V3's target can therefore learn the
weaknesses of its teacher instead of the value of the evidence.

## 2. Decomposition

For task k, horizon h and source m, with frozen forecasts:

| Quantity | Definition | Needs an outcome | Meaning |
|---|---|---|---|
| Informativeness `I` | `KL(q+ || q-)` | no | how far the source moves the forecast; the gain the forecaster *believes* it receives |
| Realized utility `U` | `l(y, q-) - l(y, q+)`, V3's cross-fitted target | yes | the gain it receives |
| Calibration gap `G` | `E[U] - E[I]` | yes | zero if the forecaster is calibrated for the statistic `log q+/q-` |
| Transfer uncertainty `V` | variance of `E[U]` between independently fitted teachers and between source domains | yes | how far the utility depends on who was trained on what |

`E_{q+}[log q+/q-] = I` by definition, so `U - I` has mean zero whenever outcomes follow `q+` as far as `log q+/q-` is concerned. This is testable per task and source.

**What to do with a source.** Let `q_a` be proportional to `q-^(1-a) q+^a`. `E_{p+}[log q_a]` is concave in a, with derivative `E_{p+}[L] - E_{q_a}[L]`, `L = log q+/q-`.
Because `E_{p+}[L] = E[U]` and `E_{q+}[L] = I`:

- `E[U] >= I`: the source is used too little or exactly right (optimum a >= 1).
- `-KL(q- || q+) < E[U] < I`: the source is over-trusted; damping it (0 < a < 1) beats both using and ignoring it.
- `E[U] <= -KL(q- || q+)`: ignoring it is best among 0 <= a.

These three cases are what the candidate's router and its explanations distinguish. V3's scalar cannot separate them.

**Routing.** `a_mt = Q(q)K(x_mt)/sqrt(32) - log n_m + beta tanh((U - lambda sqrt(V))/tau)`. `I` is auxiliary and diagnostic. Using `I` in the router and tempering the output with a
are separate ablations.

## 3. Continuous-time utility

`U(H, e_m, q_k, h, delta_m, C)`: one function of history, observation, task, horizon h, observation age delta and operating conditions. Training uses many horizons, all
read from the one survival law and scored only where the status at h is known, and single-observation deletions at several ages, besides the fresh reveal. Every survival bin is routed
by the utility at its own horizon.

## 4. Evidence interaction graph

For source groups N = {1, 2, 3} and `v(S) = [l(no fresh source) - l(S)]/R_k`, write `v(S) = sum over nonempty T within S of d(T)`. The seven numbers d are determined by the eight masks:

- `d({m}) = g_m(empty)`, `d({m,n}) = I_mn(empty)`, `d({1,2,3})` = V3's third-order contrast `I_12({3}) - I_12(empty)`.

The candidate predicts node terms, edge terms `phi(e_i, e_j, q_k, h, dt_ij, C, ancestry, modalities, disagreement)` and the three-way term, and sums them. All twelve gains and six
interactions follow from one function of the subset, so gains cannot contradict each other along different orders of addition. V3's direct gain network and rank-16 pair network do not have this
property; the inconsistency is measured. Recent observations of the history are further nodes, which carries age, temporal dependence and ancestry.

## 5. Shared and local utility

`U^(d) = U_shared + U_local,d`. The local part is a ridge regression in closed form on the shared features, fitted on the support assets of domain d; with no support assets it is exactly zero.
Training repeats an episode in which one domain is held out, adapted on a few of its assets and judged on others. Controls: shared only, local only, both, zero-shot, few-shot, and an explicit choice
to borrow nothing, made on support assets only.

## 6. Hypotheses, contrasts and failure criteria

Lower loss is better; improvement = control minus candidate, per asset, seeds averaged first.

| ID | Statement | Control | Fails if |
|---|---|---|---|
| **H1 (primary)** | Paired evidence supervision (evidence field) lowers the proper loss of a task on unseen assets | same network and capacity, trained by the task loss only | the Holm-adjusted 95% test over primary tasks does not exclude zero |
| H2 (registered) | V3 gain supervision lowers it | the same control | as above |
| H3 (registered) | The evidence field beats V3 | V3 | as above |
| H4 | The usefulness of one observation differs between tasks on the same queries | one global quality score | equal rank and calibration of utility |
| H5 | Predicted utility describes the *student's* own deletion effects on unseen assets | shuffled gain targets; the mean gain of the task and source | rank correlation or explained variance not above the controls |
| H6 | Utility damped by V transfers better to a held-out domain | the same without V | no lower routing regret |
| H7 | `U - I` differs from zero and tempering by it helps | untempered forecast | no lower loss, or `U = I` within error |
| H8 | The interaction graph predicts complementarity better than the pair network | V3 pair network | no lower held-out interaction error |
| H9 | Few-shot local utility helps, and never costs more than borrowing nothing | shared only, local only | adverse transfer beyond the no-borrowing choice |

Primary tasks (one proper loss each, Holm over the five): remaining life on Nonastreda (event log score, power-110); wear on Nonastreda and on MATWI (Student-t negative log density, raw reading of the inspection
that follows the query); damage type on MATWI (mean binary log score of flank wear and adhesion); fault type on bearings (mean binary log score). A sixth and seventh, detection status and onset, enter only when independently labelled assets
exist. Everything on these assets is **development evidence**: the ten Nonastreda tools were inspected many times before, and there is no untouched cohort.

A task is never averaged with another one. A deterioration in any primary task is reported in the same table.

## 7. What is not claimed

That a source causes a fault; that an attention weight explains anything; that this combination is new. Related work named in the task file, and selective prediction, Shapley and
partial-information methods, need a priority review before a novelty claim.
