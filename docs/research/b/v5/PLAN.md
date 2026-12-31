# B V5: neural distributional evidence learning

**Registered 26 December 2026, before any V5 network was trained or scored.** Source: `Project14_B_V5_Neural_Distributional_Evidence_Learning.md`, given by the owner on that day. Its Parts I to IV are new; its Part V is
byte for byte the first task file (SHA-256 `42010b65...`), which stays in force for the control.

**Question.** Can a model trained on other assets foretell the *distribution* of the benefit of a new observation, for one maintenance task and one horizon, and make better calibrated forecasts with it under shift?

## 1. Arms

| Arm | Network | Role |
|---|---|---|
| `v3` | width 256, 6 blocks, gain and pair network, one law | registered control, unchanged |
| `field` | the evidence field of Amendment 1 | control from this track, unchanged |
| `v4` | width 256, 6 blocks, evidence graph of 3 layers, U/I/V, bounded modifier, one law | intermediate control |
| `v5` | width 384, 8 blocks, 3 decoder layers, graph of 3 layers, 4 experts | **primary candidate** |
| `v5-large` | width 512, 12 blocks, 4 decoder layers, graph of 4 layers, 8 experts | scaling experiment |

The ablations are listed in `configs/research/b/v5/arms.yaml`. Each one changes one thing of `v5`.

## 2. Hypotheses

Lower loss is better; improvement = control minus candidate per asset, seeds averaged first, 10,000 paired bootstraps, exact sign flips, leave one asset out, Holm over the five primary tasks of Amendment 1.

| ID | Statement | Control | Fails if |
|---|---|---|---|
| **V5-H1 (primary)** | `v5` lowers the proper loss of a primary task on unseen assets | `v5-free`: the same network and size, trained by the task losses only | the Holm-adjusted test does not exclude zero |
| V5-H2 | `v5` beats V3 | `v3` | as above |
| V5-H3 | A distribution of the gain describes gains on unseen assets better than a mean and a variance | `v5-gaussian`, `v5-mse` | no lower gain log score, or worse calibration of P(gain > 0) and P(gain < -0.1) |
| V5-H4 | Learned weights of whole forecast laws beat a bounded change of attention | `v4`, equal weights | no lower loss |
| V5-H5 | Terms of pairs and triples matter | `v5-singles`, `v5-nograph` | no lower error of held-out interactions |
| V5-H6 | The domain code helps on a new domain and never costs more than borrowing nothing | `v5-nodomain`, local only | adverse transfer beyond the no-borrowing choice |
| V5-H7 | A continuous hazard is no worse than bins of 60 s at the same event scores | grid and flow decoders | higher loss |

V5-H5: the arm without effects (`v5-noeffects`, called `v5-singles` in this table) forecasts no pairs. Its row in the report therefore says that it makes no such prediction; the errors of pairs are compared with `v5-nograph`, and beside them stands the error of the forecast "no interaction" (`squared_zero`). The loss of a primary task is compared for both arms.

The campaign on a new data set compares ways of adapting `v5`; those on a new setting or device compare `v5` with `v5-free`, `v5-plain` and `v5-nodomain`. Neither V3 nor V4 runs there, so these campaigns say nothing about V5-H2 or V5-H4.

**Selection** uses validation assets inside the training population only. **Null controls:** shuffled gains, the world `null`. A larger network that loses to the small one is a valid result and is reported.

## 3. Choices where the document leaves room

| Question | Choice |
|---|---|
| Common scores for all decoders | Every law is sealed in a form the common scorer reads: chances for classes, a mixture of Student laws for wear, survival at the edges of 60 s bins for lifetime. Mixtures are exact at these edges. The continuous density is used for training and reported beside it |
| Width of the graph query | One graph per task. The horizons of one lifetime share it and differ in the utility network, so the pairs of nodes are not multiplied by twelve horizons |
| Nodes | One node per recording. Default: the latest 16 of each source and one pooled node for the rest; `all` is the exact reference on small examples |
| "Same device" bit | Same kind of sensor. All recordings of one asset come from one machine |
| Lifetime weights | One set per cutoff, from the average router input over the horizons 0, 60, 300, 600 s and eight quantiles of the training grid. Survival curves are never mixed with weights that change over time |
| Steps | Branch `step-21-b-v5`, progress note `step-21.md` |

## 4. What is not possible here

The same limits as before: no independent annotation of onset, no untouched cohort, no GPU released, fault classes only for bearings. Every part is built and tested on fixtures; the cells without data say so.
