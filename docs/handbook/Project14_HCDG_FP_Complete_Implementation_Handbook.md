# Project 14 | Multimodal wear and remaining life prediction
## HCDG-FP • Complete implementation handbook • 22 December 2026

This edition preserves the 19 December version 2 design and adds a build sequence, integration fixtures and numerical verification in Part III. First-person repository observations in Parts I and II refer to that earlier audit. The numerical examples in Part III were rerun separately without the real label file.

**Navigation**  ·  [Decisions](#decisions)  ·  [Technical specification](#specification)  ·  [Losses](#losses)  ·  [Experiments](#experiments)  ·  [References](#references)  ·  [Build guide](#build)  ·  [Verification code](#verification)

**Decision.** Build a small probabilistic model of cumulative wear and tool-specific degradation speed. Test whether the evidence available at each machining pass improves the estimated distribution of time to a wear limit. Preserve the existing WP09 pipeline as the comparison arm. Use the neural representation ideas from MDRUL as individually testable improvements to the observation model. The first experiment determines what a wear reading represents.

This guide consolidates the latest MDRUL proposal, the Plan B assessment and the HCDG-FP technical design. Part I fixes the execution order, defaults, contested choices and experiments. Part II supplies the detailed module equations, interfaces, risk register, implementation map and bibliography. Where Part II discusses alternatives, Part I specifies which to build first. Candidate configurations remain research hypotheses. No production model has been fitted.

**Reading guide.** For the data audit start at I.1. For a first implementation use I.2–I.6 and sections 4–8. For the neural extensions use I.7. For experiments use I.8–I.10 and sections 11–15. For causal assumptions see sections 3 and 9. The final sections separate supported observations from claims requiring new experiments.

<a id="decisions"></a>

# Part I • Decisions and executable experiment design

## I.1 The high-priority finding in the released labels

I recomputed all differences between recorded wear readings on each of ten tool trajectories using the checked-in wear.json at revision af87d7f. I kept each trajectory in stored order, included the recorded continuation after threshold, used raw wear_um, and paired record j with j+n within each tool. The following counts are pooled descriptive comparisons. Overlapping pairs are dependent. The data have previously been examined and cannot serve as new confirmation.

| Separation in records | Pairs | Same B suffix | Negative change | Negative fraction | Median exposure gap in seconds | Median signed change in µm |
|---:|---:|---:|---:|---:|---:|---:|
|1|502|0|189|37.65%|96.95|2.74|
|2|492|0|163|33.13%|193.79|4.28|
|3|482|0|122|25.31%|290.763|6.145|
|4|472|472|1|0.21%|387.44|7.63|
|5|462|0|73|15.80%|484.355|12.145|
|6|452|0|73|16.15%|581.091|14.580|
|7|442|0|38|8.67%|677.931|14.825|
|8|432|432|0|0%|774.83|16.95|
|9|422|0|36|8.53%|871.718|21.075|

The one negative four-record pair goes from T10R8B2/end to T10R9B2/end, a decline of 0.43 µm. The return to 15.8% negative changes at lag five is especially informative. Longer gaps alone are an incomplete explanation for the pattern. Lag and B matching are confounded by the repeated order. The repository parser calls B a block. This observation establishes periodic structure in the labels. It does not establish that B indexes distinct edges, that the physical process is monotone, or that a lag-four predictor generalizes.

**Decision before training.** Trace T/R/B identifiers through raw acquisition documentation, tool photos, force hashes, exposure computation, annotation instructions and the physical cutting sequence. Check if four records are four cuts, four positions after one cut, or repeated views. Count valid force roots and timestamps per run. Confirm whether each label was independently graded or constrained by previous labels. Plot every tool by exposure, colour by B, show duplicate force roots and inspection release. Repeat the table within pre-threshold prefixes for each endpoint and report per-tool fractions. Never turn 40 B histories into 40 independent experimental units.

| What the audit establishes | State model | Clock and target action |
|---|---|---|
| One cumulative wear state with repeatable view differences | One W plus a population block offset in the annotation or sensor equation | Keep verified exposure, compare against no offset |
| Different physical edges with their own load | Correlated edge states sharing a tool prior | Advance each by verified engaged exposure, select max or other measured statistic only if the engineering target defines it |
| Multiple views of one physical cut | One transition with a joint measurement group | Charge cutting duration once and release views in actual order |
| Meaning unresolved | Keep v8 logical clock for reproduction and use same-B changes as diagnostic supervision | Present registered-label forecasting only. Defer claims of physical degradation kinetics |

For one state, test the observation model below. Index m denotes the particular instrument or annotation source and b the acquisition block. Do not assign an image-dependent offset automatically to the force channel.

$$
z_{imk}=a_m+\lambda_m W_{ik}+d_{m,b(k)}+u_{im}+\epsilon_{imk},\quad
\sum_b d_{m,b}=0,\qquad d_{m,b}\sim N(0,\sigma_d^2).
$$

Fit the constrained block effects using training tools alone, under shrinkage. Begin with a population offset and no individual offset. Compare no offset, block only, and the same model with a persistent source offset. Report change in held-out increment error, predictive score and residual periodicity. Estimate effects only for known acquisition metadata available online. For unseen blocks integrate a prior. A position-sensitive bias that changes with wear calls for a separately tested interaction or a different measurement definition. If annotation offsets are used, retain the original registered endpoint for comparability and identify latent wear as a separate outcome.

If separate edges are confirmed, use log r_ie = μ + u_i + v_ie, with v_ie centred within tool and shrunk across edges. For an any-edge limit use the joint probability that every edge remains below the limit, conditional on shared tool effects and exposure. Multiply conditional edge survival only if the residual edge processes are conditionally independent. Integrate over shared effects afterward. Verify using joint simulation. Never multiply marginal survival estimates from correlated edges. A maximum-width threshold and the historical single-trajectory label can represent different tasks. Report them separately.

## I.2 Resolve conflicts between the three plans

| Earlier proposal | Decision for this implementation |
|---|---|
| First dulled and older five-fold protocol in MDRUL | Archive as historical comparison. Primary reproduction uses the later v8 clock, registered 110 µm label, ten outer tool folds and four inner rotations |
| Query after the inspection | Primary query follows the existing pass-end forecast before that inspection is released. Add a separately named post-inspection experiment for both competitors |
| A five-state HMM and state experts | Use the original A pipeline and a matched MDRUL comparator. The physical core has a single predictive distribution |
| Frozen encoders, masks, reference subtraction, quality indicators | Reuse after prefix and ancestry tests. Compare their incremental value to the low-dimensional descriptor baseline |
| SSL, shared/private embeddings, cross-modal attention | Controlled observation experiments, admitted individually under I.7 |
| Freshness decay applied to evidence already assimilated | Record once at origin. Time propagation handles aging. Age may explain representation quality in a comparator |
| All modalities trained independently | Include force, tool vision, chip/work imagery and text interfaces. Count evidence by physical origin. Use source-tagged report segments |
| Multiple simultaneous latent mechanisms | Wear and static rate first. Require separately measurable evidence before naming another state friction, chipping or temperature |
| A new parallel repository | Keep the design isolated with a read-only adapter to pinned WP09. Deployment location is a packaging choice. No repository was created or modified |
| QIT-CEMC | Defer until independent lifecycles, labels and compatible clocks are verified |

## I.3 Lock the estimand before writing training code

**Primary historical benchmark.** At every eligible pre-event pass-end query, predict the remaining seconds to the registered smoothed 110 µm endpoint. Use precisely the same eligibility file as the baseline. Score the distribution mean for compatibility with the reported mean forecasts. Also report the median separately because the median minimizes expected absolute error. If the survival tail cannot be integrated reliably, report the tail issue and score both competitors on a common restricted horizon as a separate task.

**Scientific validation.** Test forward prediction of raw annotated wear, differences and a physically adjudicated crossing interval where available. These separate sensor quality from dependence on the label smoothing rule. Do not infer the latent event from a noisy isolated exceedance without an adjudication rule. Keep the 90 and 130 µm tasks as sensitivity analyses.

**Decision task.** At each eligible query predict the probability of crossing within 300 and 600 additional cutting seconds. Select one alarm policy using source validation, freeze it, then report missed events, premature replacements, lead time and discarded life. Record the first alert and its timestamp per tool. If the use case requires two consecutive alerts, evaluate that as a different prespecified policy with its extra latency. With elapsed-life cost and missed-event cost unknown, report the trade-off curve. The v8 operational table reported two misses and seven premature alerts for raw A versus two and six for elapsed life. An MAE improvement alone will not justify a deployment recommendation.

**Primary method comparison for development.** Use A1rwW+M3 rerun on all matched rotations as the principal comparator, plus raw A1rwWF and the selected A1rwWF+M3. In a prospective cohort lock one comparator before access to outcomes. Use tool-average interval score by negative log probability for defensibly bracketed or censored crossings. Use the same time bins and label conventions for every model. If the new cohort provides only exact registered point labels, prespecify common time bins before enrollment. Avoid retroactive switching to whichever metric wins.

## I.4 Minimum model to implement

| Interface | Initial implementation | Diagnostic that determines retention |
|---|---|---|
| Event ingestion | Causal replay, immutable root and availability table, verified clock | Future changes leave issued forecasts unchanged |
| Force | Source-scaled ridge over 60 descriptors and masks | Beats exposure-only prediction on held-out increments |
| Tool image | Frozen DINO patches with source PCA and ridge, plus quality | Predicts wear after accounting for exposure and block |
| Chip and workpiece | Direct seven numeric statistics and masks when released | Adds value beyond force in all matched rotations |
| Text | Allowlisted clauses with origin IDs, numeric parser then Qwen proxy | Helps when raw feed unavailable without counting it twice |
| State | Nonnegative initial wear, lognormal rate hierarchy, c=1 baseline | Improves future wear predictions over fleet fixed rate |
| Observation law | Calibrated affine response, Student-t with fixed ν=5 and constant scales first | Compare Gaussian and quality-dependent scale by held-out score |
| Inference | Float64 wear × log-rate grid, moment-preserving kernel | Stable distribution under mesh refinement |
| Output | Survival CDF, quantiles, crossing risk, trace of used evidence | Same threshold order, correct tail and endpoint handling |

The first integrated run uses compact heads. The neural modules share the same event contract and can replace a head after validation. The architecture supports text even during a clean run where all text clauses are redundant. In that case the correct trace records zero additional text factors.

**Avoid the clock shortcut.** First fit sensory heads without total exposure, tool ID, lifecycle index or final length. Local window duration and sensor quality remain permissible. Fit a separate exposure-only indicator. If adding time to the head later, calibrate p(z | W,s,C) and compare to a time-only head. A sensor that simply reconstructs elapsed exposure should provide negligible conditional information. Reusing the fleet clock through every sensor can make a posterior falsely precise.

## I.5 How a query is processed

Consider a hypothetical cutting sequence. At 1,000 seconds a pass ends and force root F10 is available. The filter advances by the verified cutting dose and applies F10. The forecast is written. Inspection V10 is released afterward at the same dose. Its factor updates the current belief once. That update cannot change the saved 1,000-second forecast. At 1,100 seconds F11 is unavailable. The filter advances by 100 seconds. A report contains a copy of F10 and a description of previously unavailable chip image A10. Ignore the repeated force clause. If A10 really existed and the report was accessible, attach its proxy at 1,000 seconds and recompute from the affected checkpoint. At 1,200 seconds the raw A10 descriptor arrives. Replace its proxy, rebuild its joint residual group and replay to the present. If A10 was never acquired, no derived A10 clause could exist in that outage scenario.

For each query store both the visible information and the factors actually used. Include exclusion reasons for duplicates, conflicts, failed quality checks and unsupported historical summaries. A factor describing several nonadjacent origins is excluded from the local filter unless it can be decomposed. Exact reconstruction of the available-history posterior is the reference implementation. Optimize checkpoint replay only after matching it.

**Cold start and total outage require separate tests.** With no evidence since installation, output the fleet distribution at present exposure and compare with an elapsed-life survival model. During a temporary outage propagate the last individualized posterior. Do not reset the tool to the fleet mean. If deterioration during loss of all evidence is severe, report a source-validated elapsed fallback for cold start separately. At test time no outcome may choose the fallback. If the cutting clock itself is unavailable, flag exposure as unknown and provide scenarios over plausible exposure only if externally justified.

## I.6 Learning degradation speed from changes

Given two released observations at the same verified block, the static additive block and tool offsets cancel in differences. Use the actual exposure gap and the actual origins. A difference target for training is

$$
D_{i,j,k}=y_{ik}-y_{ij},\qquad
L_{\rm pair}=\operatorname{Huber}_{1}\left(\frac{(\mu_{ik}-\mu_{ij})-D_{i,j,k}}{s_D}\right).
$$

Estimate the positive robust scale s_D using training pairs only. Start with one-run and two-run same-B differences where validated. Compare with mixed-block pairs of similar exposure and with a level-only control. Exact matching may be impossible when B and lag are deterministic. State this limitation and use simulation with varied acquisition order to check confounding. Sample equal tools and gap categories before selecting pairs. Do not sum several overlapping differences as independent filter observations. One-step raw change is a diagnostic. Report the signed residual by B, error by gap and whether fast/slow tool ranking improves from prefixes ending at fixed exposure values. Raw difference supervision can improve a head without granting access to the true wear of a test tool.

## I.7 Neural representation experiments retained from MDRUL

Use this sequence only after the simple calibrated heads have produced a reproducible reference. Every variant must output an observation statistic, calibrated scale, support mask, origin and ownership set. Recalibrate on source out-of-fold predictions whenever the representation changes.

**A. Token adapters.** Mantis 12 × 256 plus three axis descriptor and one cross-axis descriptor token give 16 force tokens at width 64. DINO gives nine × 384 projected to width 64. Qwen gives up to four × 1024 only when segmented embeddings were actually cached. A single whole-report vector cannot be reshaped into four independent clauses. Maximum 29 tokens per event with masks. Pool each modality with two queries and project concatenated outputs to 64. Use train-only scaling, type and position embeddings. Compare to frozen PCA heads under the same evidence. Distinct preprocessing or recomputed corruption caches require distinct hashes.

**B. Masked force pretraining.** Mask approximately 40% of time-bin tokens in contiguous groups and optionally a whole axis with probability .15. Suppress every descriptor derived from the hidden samples or axis, including cross-axis features that reveal them. Decode only held-out entries. With a fixed feature target H and masked positions M, use

$$
L_F=|M|^{-1}\sum_{j\in M}\operatorname{Huber}(D(Z)_j-\operatorname{stopgrad}(H_j))
+0.5L_{\rm masked\ descriptors}.
$$

A cached-token reconstruction test measures representation learning. To claim raw-sensor robustness, corrupt the waveform and recompute affected features. Use fit tools only throughout pretraining.

**C. Image pretraining.** Precompute two mild photometric versions without changing edge geometry. Use the VICReg family of objectives with squared representation difference, hinge on feature standard deviations and off-diagonal covariance penalty. For feature batches A and B use

$$
L_I=25\|A-B\|_F^2/(nd)+25[V(A)+V(B)]+[C(A)+C(B)],
$$
$$
V(A)=d^{-1}\sum_j[1-\sqrt{\operatorname{Var}(A_j)+\epsilon}]_+,\quad
C(A)=d^{-1}\sum_{j\ne k}\operatorname{Cov}(A)_{jk}^2.
$$

Draw tool-balanced batches and monitor effective rank, feature variances, downstream geometry and raw increment errors. Revert to frozen descriptors if collapse or poorer generalization occurs. A strong blur is a robustness test, not automatically a label-preserving training view.

**D. Optional shared and private features.** For pooled z_m of width 64 use shared s_m of width 32 and private v_m of width 16. Align only shared features. Estimate the squared Frobenius norm of the cross-covariance between tool-centred s and v as an optional decorrelation loss. Training-only centring must never consume the future prefix at inference. Decorrelation does not establish independent causal factors.

**E. Soft alignment.** For a force anchor j compare only valid observations from distinct roots of the same training tool. Set target probabilities proportional to exp(−|s_j−s_k|/h), with h initially the median training pass gap. The predicted probabilities are the softmax of cosine similarities divided by a positive temperature. Minimize forward and reverse cross-entropies with separately normalized targets. Skip anchors with no valid competition. Exclude report/source duplicates. Positive pairs may be available later for offline training, yet prediction at the original query still excludes unreleased observations. Compare time-only, shuffled pairs, and within-block controls. Test a tool-identity probe on held-out pass blocks of the same training identities. A rising identity score or no improvement in held-out wear changes argues against alignment. A low probe score cannot prove invariance.

**F. Optional temporal prediction.** Use a small GRU taking the prefix and a specified forecast horizon. Minimize squared error to a stop-gradient moving-average teacher embedding at a future target. Do not supply the future realized pass duration unless it was scheduled and known at query. A scalar ordering hinge [margin − (score_later−score_earlier)]_+ can reward clock memorization. Test it separately against exposure-only and omit it unless it improves incremental sensor information.

**G. Reliability and attention comparator.** Compare a quality-weighted mean with four-query cross-attention on fresh shared tokens. Estimate r_m by a small network from quality, knownness and optional agreement. Use quality-only as the control because agreement can suppress the uniquely informative sensor. For available sources normalize a_m r_m over valid sources. With no valid source skip the update. Add log weight to token attention logits and subtract log valid-token count for that modality so a larger token bank does not automatically dominate. For four queries of width 32 use scaled dot products divided by sqrt(32), concatenate the four outputs and project 128→32. Mix the weighted mean and attention with an initially .9 mean weight. If used in the physical model the combined output is ONE calibrated observation owning its union of sources. Remove those individual factors. For delayed, partly overlapping sources, prefer the independent source resolver until a joint implementation passes exact replay tests.

**H. MDRUL comparison arm.** A combined 115-vector requires 32 fused + 48 private + 3 availability + 16 context + 16 history. If dimensions differ derive them from the manifest. Separate the history channel from the observation likelihood to avoid reusing old evidence. Compare fit-only PCA-16 to 115→64→16 bottleneck, use frozen embeddings while fitting emissions and monitor variance/rank on any joint update. Use four transient states and one absorbing state with forward rates q_j=softplus(a_j)+ε, diagonal −q_j, last row zero. P(Δs)=exp(QΔs). Use filtered transient probabilities normalized conditional on survival for a positive-RUL lognormal mixture. Endpoints use transient survival or absorption density as appropriate. For observed RUL use negative log mixture density and for censoring negative log mixture survival. Compare with common binned masses. Report HMM first passage separately. This comparator isolates what the physical state contributes.

**I. Training order and objective safeguards.** Start without SSL. Test force and image pretraining separately, then alignment, temporal prediction, attention, shared/private features and optional joint optimization. Suggested epoch ceilings 50 for pretraining, 50 alignment, 30 temporal. Restore the best monitor checkpoint and use median inner best epochs for refit. Keep protected outer tools out of every stage. Normalize auxiliary optimization terms by a fixed positive training-only reference when needed. Never rescale reported likelihoods. Drop a term whose reference is effectively zero. Tune at most two weights per study. Do not enforce clock decline or monotone predicted RUL across new evidence. A genuine downward revision of estimated wear can increase predicted remaining life.

## I.8 Robustness training corrected for uncertainty

Use complete and corrupted histories from the same training tool. For the first integrated model, use a proposed batch mix of 50% natural histories, 20% full feed or source deletion, 15% outages in contiguous blocks, 10% delayed evidence and 5% sensor corruption. These numbers define an engineering starting configuration. Run one no-augmentation control. Separately test more severe and combined patterns. Sample root removal before encoding and feed removal after acquisition. Apply all corruptions before any affected reference or summary is computed.

Train forecasts against the true available training outcomes under each view. Let ℓ_i(v) be mean within-tool event or future-wear negative log score, on comparable eligible queries. An optional joint robustness objective is

$$
L_{\rm views}=N^{-1}\sum_i\left[(1-\eta)\ell_i(\mathrm{natural})+
\eta\sum_v\pi_v\ell_i(v)\right].
$$

Use η=.5 and probabilities conditional on corrupted views if applying the proposed mix. This replaces the corresponding clean-only score terms. Avoid applying dropout weights twice. A quality-prediction auxiliary BCE on injected corruption labels is a diagnostic of corruption detection. It does not calibrate physical wear automatically. Remove the earlier penalty that punished larger predictive standard deviations after a sensor vanished. That penalty rewards unwarranted certainty. Enforce equal posteriors only for information-equivalent transformations such as identical duplicate clauses. For real missing information evaluate log score, interval width and coverage together.

## I.9 Selection, falsification and the execution budget

The first matched experiment uses four acquisition variants with the same encoder inputs and data splits. Compare level only, same-B differences, observation block effects, and both together. Keep the clock and measurement family fixed. Repeat the winning training-only configuration against a fixed-rate population model to isolate individual adaptation. Then compare linear versus transformed time, and add one source at a time. Include a block-only plus time model. If it performs as well as sensors, the acquisition shortcut is the main result and claims about learned physical sensing should be narrowed.

For a fixed configuration, 10 outer folds × 4 rotations × 3 seeds gives 120 inner fits and 30 refits. With seven leave-fit-tool-out calibration fits per inner fit the upper count is 840 auxiliary head fits before refit calibration. Cache identical fit scopes only when monitor role, transformations, root masks, seed and hyperparameters also match. Run low-cost analytic and ridge components first. Profile one full training role and one replay before reserving cluster resources. Time the entire experiment including calibration. If resources are limited, reduce model variants before reducing held-out tools.

**Selection convention.** Reject integrity failures. Among remaining alternatives choose on validation tools using a predeclared common proper score, then simpler model if scores are indistinguishable within a prespecified engineering tolerance. Never select by test tool, best seed, or best outage after evaluation. Report paired per-tool results for the same data, plus a leave-one-tool-out influence analysis of the reported improvement. If metrics disagree, retain the prespecified primary result and discuss the trade-off. Small sample and repeated historical exposure restrict inference.

**Prospective design.** Collect a fresh series with independently verified tool/edge identity, initial calibrated image, repeated blinded wear grades, an independent microscopy check at sampled passes, documented context, timestamps and acquisition failures. Record operator notes before future outcomes become visible. Where physically feasible vary viewing order independently of cutting time to separate block effects. Hold some settings and complete tools outside model development. Determine the cohort size from the paired effect and uncertainty that matters to the application. Log the planned stopping rule and any missing tools. Freeze predictions before accessing outcomes.

## I.10 Acceptance checklist

- [ ] The data dictionary resolves the meaning of T/R/B, clock units, duplicated acquisitions and the order of every release. Where unresolved, the claim is explicitly limited.
- [ ] Every runtime feature can be reproduced from the visible prefix. Changing future labels, future images or unreleased clauses leaves early forecasts identical.
- [ ] The reference operator knows exactly which training groups fit each transform and calibrator. All tool-identity and target-leakage controls pass.
- [ ] The filter conserves probability and resolves small increments. Independent survival simulation, grid refinement and full-history replay agree within frozen tolerances.
- [ ] Clean, absent, delayed, recovered, stale and duplicate sources have explicit expected behavior. Identity aliases cannot reduce interval width.
- [ ] Each comparison includes exposure-only, block-plus-exposure, strongest matched A, compact direct regression, and a censor-aware forecast comparator where supported.
- [ ] Results include the per-tool distribution, worst outage, late bias, uncertainty width and coverage, alarm outcomes, computation time and all exclusions.
- [ ] The transfer report distinguishes unseen tools, unseen conditions, zero-shot datasets, few-shot calibration and measured-inspection access.
- [ ] The manuscript distinguishes data-driven predictive hypotheses, mathematical guarantees conditional on assumptions, and physically tested causal effects.

<a id="specification"></a>

# Part II • Technical reference, equations and implementation contracts

## 0. Executive decision, scope and research task

**Main scientific question:** can a physically anchored, hierarchical posterior over tool-specific degradation rate and wear, updated with delayed and correlated multimodal evidence, provide better calibrated first-passage RUL forecasts and more reliable predictions under missing evidence and sensing changes than the strongest existing WP09/A1rwW/A1rwWF baselines?

**Primary experimental task:** online distribution of remaining cutting exposure to first crossing of a prespecified wear threshold, using only observations released by each query. Nonastreda threshold 110 µm; 90 and 130 µm sensitivity. Primary sensor-only setting never ingests raw measured wear labels at forecast time. Additional measured-inspection prefix mode is a separate task, not the primary model. MATWI wear definition and threshold (200 µm in the repo study) must be audited with censoring; PHM2010 late, descriptive transfer using official labeled cutters only. Do not equate time to end-of-recording with failure. Report seconds of cutting exposure, not wall-clock lifetime.

**Secondary tasks:** raw annotated wear agreement; future wear increments at fixed physical horizons; probability of threshold crossing in 300/600 s (or preregistered context-appropriate horizon); robust sensing and source utility; conditional domain transfer; optional model-based mechanism diagnosis. No prediction of cutting parameter intervention effects from current observational data alone.

**Final architecture = HCDG-FP core + gated extensions**, not an architecture that enables all modules on day one. Core: physical wear W + positive static tool-specific rate r, candidate nonlinear exposure clock, robust calibrated modality evidence, explicit observation provenance and timing factor graph, deterministic numerical Bayesian inference, first-passage survival. This structure is already causal in the precise sense of an assumed directional generative SCM with explicit observation interventions. It is NOT claimed to be an identified causal graph. Optional discovery/mechanisms are hypotheses, and prediction alone cannot justify causal orientations.

**Three modality types:** force/time-series, vision (tool and chip/workpiece), text. The architecture supports all three even if one modality is missing. In the present dataset synthetic text is derived from existing observations, so it is an alternative representation or proxy of its sources, not an independent physical measurement. To claim a contribution from three independent sources, collect genuine independent notes or document uncaptured independent source information within text. Do not force a third expert to fabricate novelty.

Keep the implementation isolated from WP09 and its ledger. The existing repository stays unchanged.

## 1. Evidence audit and recursive design decisions

### 1.1 Pinned repository snapshots and data
The branch API was re-queried during this turn. As of the audit, heads matched the previous snapshots: main 07de0dcc3abff3b0c3a0c353fd43a8be20f299fc; rca-loop 38102486627ba1e122a1e361810aecf9cf35d13e; labels/nonastreda-wear-v1 af87d7f4a4918c4976f34bdefe3d2b385c775f8f. All v8 citations below refer to that last snapshot.

[R1] [DECISIONS.md](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/DECISIONS.md) — IT-006, IT-007, outer test exposures and protocol.
[R2] [V8 A1rwWF report](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/docs/v8/V8_A1RWWF_REPORT.md).
[R3] [H-006 root cause](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/docs/final/ROOT_CAUSE.md).
[R4] [Label card](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/labelsets/nonastreda-wear-v1/LABEL_CARD.md), [wear.json](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/labelsets/nonastreda-wear-v1/wear.json).
[R5] [Tool-lab reports](https://github.com/taanakoum/HMM-model/tree/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/rca_analysis/tool_lab/results).
[R6] [RCA IT-006 review](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/reviews/RCA-IT-006.md).
[R7] [Replay](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/wp05/replay.py), [wear state](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/wp09/wear_state.py), [life filter](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/wp09/life_filter.py), [maintenance log](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/wp09/maintenance_log.py), [reference](https://github.com/taanakoum/HMM-model/blob/af87d7f4a4918c4976f34bdefe3d2b385c775f8f/wp09/reference.py).
[R8] [Main results](https://github.com/taanakoum/HMM-model/blob/07de0dcc3abff3b0c3a0c353fd43a8be20f299fc/RESULTS.md), [main pipeline](https://github.com/taanakoum/HMM-model/blob/07de0dcc3abff3b0c3a0c353fd43a8be20f299fc/PIPELINE.md).

### 1.2 What empirical evidence demands (not design optimism)

| Verified repository evidence | Consequence for architecture |
|---|---|
| A1rw/A1rwW/A1rwWF 615/524/488 s equal-tool inner MAE on folds 0–6; A1rwW+M3 456 s, elapsed 745 s [R2] | Strongest matched comparator includes M3; adding a learned life filter alone was not a clear advance. |
| All-fold inner A1rwWF 526 s; historical outer raw 503 vs elapsed 701 s, paired delta −198 [−415,+30], 6/10; selected M3 520 s, −181 [−360,+14] [R2] | Confidence intervals overlap zero, not confirmed superiority. Use all folds and multiple seeds, no optional stopping. |
| Inner HMM first passage 1,473 s vs mixture 526 s. Raw outer near-end bias +294 s, outer 90% coverage last 600 s 75% [R2] | One physically coherent survival model and late-life calibration, not another unconstrained correction. Note outer first-passage MAE not reported. |
| Rate/life correlation −0.73/−0.77/−0.84 at first 1000/1500/2000 s; measured-wear two-parameter model 495 s [R3] | Estimate rate and wear jointly; early information limits cannot be overcome by attention alone. |
| Synthetic added per-reading noise 0/5/10/20/30 µm → RUL MAE 497/534/612/712/735 s, elapsed ~700 [R3] | Within-tool noise around 10 µm is an engineering target, not a universal bound or learned sensor accuracy. |
| Force bank alone 18.8 µm / 763 s; + raw lagged chip/workpiece stats 14.4 µm / 554 s, 8/8 tools improved, fold-0 inner lab [R1] | Direct numeric chip/work branch highest-priority new signal; generated text retains less. Development scope, not external confirmation. |
| DINO/LoRA weak and tool-dependent; DINO CLS around 18.9 µm, within-tool SD ~20 µm; LoRA 17–61 µm [R3,R5] | Physical image measurement and calibrated quality more pressing than fine-tuning a larger encoder. |
| IT-003 measured-inspection random-drift/inverse-Gaussian only 645 vs 709 s (5 v7 folds), mid-life error worse [attached plan; R1/R5 should be matched to exact reports before comparison] | Measured wear is not a guaranteed bound or win; compare nonlinear and linear processes on identical v8 protocol, no single-fold 363 s result as main proof. |
| A1rwWF reviewer NEEDS_MORE: precision/leak flag, environment test failures, seed 0, optional partial-fold comparison, H-006 mechanism unconfirmed [R6] | Reproduce old pipeline, resolve issues, maintain separate baseline not replacement. |
| Four historical outer peeks, all ten tool labels examined [R1,R3] | All further Nonastreda numbers exploratory/development despite nested split. Prospective new tools required for genuine confirmation. |
| Asynchronous replay already implemented; F1 didn't fire for old data, carry-forward can increase late optimism [R3,R7] | Asynchrony alone not novel; new contribution is origin/release semantics, replacement of dependent factors, physical-time inference and matched tests. |
| MATWI sensor defects and weak wear model; condition combinations nearly tool-identity confounded [R5,R8] | Do not pool incompatible endpoint tasks, or equate condition holding-out with causal intervention. |

Noise MAE and within-tool residual SD differ. Report both, per-tool intercept, temporal autocorrelation, long-window increment prediction and calibration. The 10 µm target applies to the reported stress test and is not an empirically established universal ceiling.

### 1.3 New read-only data diagnostic and numerical proof checks (earlier numerical checks)

Read `wear.json` directly, using only checked-in raw wear values (not smoothed values). 10 tools, 512 readings; 189 of 502 adjacent within-tool differences negative (37.65%); median gap 96.95 s; median absolute adjacent observed change 7.61 µm; first observed raw wear range 22.55–39.05 µm; overall recorded range 22.55–346.66 µm. Negative adjacent differences may be measurement variability, imaging geometry, edge identity, or true local non-monotone measurement definition; this is not proof of noise alone. Monotonicity should apply to explicitly defined cumulative latent degradation; audit physical edges. First observation is after positive exposure, NOT W(0). Do not fix W0 to first raw wear or to zero. All ten tools' labels used for this descriptive check, thus not independent confirmatory evidence.

Synthetic tests (NumPy 2.3.5, SciPy 1.17.0; seed 20261219; 300,000 draws) using s=1.0 ks, h=1.2 ks, c=1.5, r=14 µm per transformed unit, κ=.2, W=40 µm, b=70 µm: a=11.31563667, scale=2.8 µm. Exact Gamma-CDF survival .46720385; Monte Carlo .46828667 (SE .00091091, discrepancy 1.19 SE); increment-split Monte Carlo .46754333. This validates the formula conditional on fixed parameters, not the model's real-data assumptions.

Grid diagnostic: 30 steps shape=.5 and scale=2 (mean 1 µm each), exact accumulated mean 30 and P(ΔW<30)=.534346. Naive nearest-bin increment rounding and proposed linear projection:
| spacing µm | rounded mean | linear projected mean | rounded CDF | linear CDF |
|---:|---:|---:|---:|---:|
| 5 | 18.0681 | 30.0000 | .884327 | .522181 |
| 2.5 | 24.9717 | 30.0000 | .732696 | .524356 |
| 1 | 28.6122 | 30.0000 | .598670 | .531325 |
| .5 | 29.4967 | 30.0000 | .558615 | .533453 |
A correct first moment does not guarantee a correct distribution; refine grid until RUL score and quantiles converge. This synthetic check rules out naive rounding and motivates moment-preserving propagation. With prior N(50,20²), one Gaussian observation 70±10 gives posterior 66±8.944 µm; counting identical evidence twice gives 67.778±6.667 (false confidence and shifted mean). It justifies explicit provenance alias invariance. No model was trained, no raw sensor streams opened, no upstream code changed.

### 1.4 Plan B vs Plan C synthesis and rejected assumptions

| Prior element | Final decision | Rationale |
|---|---|---|
| Time-transformed gamma c≈1.5 | candidate M1; fixed c=1 M0 remains mandatory | The label card selects the power family and lists several candidate exponents. It cannot establish a universal physical exponent. Learn/compare using raw source-only measurements and forward predictions. |
| Smooth nonlinear process | primary candidate alongside linear | Nonlinear gamma still mis-specified for jumps/reset; inspect residual and sensitivity. |
| Tight W0 prior identifies offsets | reject as general assertion | W0 and offsets are algebraically confounded; first observed W at s>0; independent baseline or strong justified calibration needed. |
| All 4 latents W/F/C/T enabled | W+r core; F exploratory; chip damage only with annotations; thermal deferred | No validated friction, thermal or chipping measurements on Nonastreda. Photos alone don't identify F separately. |
| Independent PoE text + raw | reject even with covariance fix for deterministic duplicate | Source ancestry is structural and stronger than a learned covariance. |
| 2,000-particle RBPF "deterministic and cheap" | optional tested alternative | Static-parameter particle impoverishment; seed reproducibility not determinism; grid must be tested, particle inference also benchmarked. [L6] |
| Missing always widens posterior | reject as mathematical guarantee | Information gain is absent; particular posterior variance can change nonmonotonically, assess calibration and aggregate effect. |
| PCMCI etc on 12–15 nodes | optional small observed graph and synthetic power first | Serial dependence, irregular sampling, few tools; multiple testing confounding. |
| Graph predictive winner earns "causal" claim | reject | Predictive performance does not identify direction or causal effects. Equivalent structures may predict equally. |
| Backdoor adjustment from MATWI conditions | reject | Unknown confounders/positivity and tool identity; exploratory scenario only, no intervention loss. |
| 8 losses simultaneously | reject | Many unsupported supervision objectives; use staged proper scores, optional graph/geometry only with data. |
| MATWI/PHM automatically fresh confirmatory | reject | MATWI has already been analyzed; need documented untouched target tools or prospective independent cohort. PHM only three labeled cutters. |
| Preserve existing features/replay | adopt | Do not rebuild working components or disrupt A. |
| HMM hybrid | matched comparator/optional discretized state | Primary HCDG does not need neural HMM or second RUL head. |

## 2. Data model, chronology, labels and causal question

Tool i, environment/domain d, physical edge e (only when verified), event k. s is cumulative cutting exposure in kiloseconds, s=τ_seconds/1000; t is availability order or physical wall time if recorded. Distinguish origin s_o (point or interval) from release t_a. Query at (s_q,t_q). History H_q contains only events t_a≤t_q, releases consistent with original forecast order. Zero-dose inspection events do not advance physical wear. Future data appended cannot alter earlier saved forecasts. Do not use true normalized life fraction or final tool life at inference. The source schema includes the following fields.
`tool_id, edge_id?, pass_id, root_id, parent_root_ids, origin_s0, origin_s1, release_order, release_wall_time?, timestamp_quality, context_status, sensor_type, modality, acquisition_quality, valid_mask, feature_hash, input_provenance, label_pointer (training/eval only)`.
Roots are physical acquisitions or documented independent operator observations. Hash duplicate sensor data; repeated embeddings or transformations share root. Reports inherit parent closure. Root identity and origin are not themselves a health input.

The repository uses 512 logical passes and 1024 pass-end/inspection events in overlay; 134 force duplicates detected in original release, earlier duplicates masked. Preserve existing replay and diagnose copied duration uncertainty, acquisition identifiers and logical edge mapping; B/R names alone do not prove physical cutting-edge independence. The label card 110 µm threshold was selected on pre-registered reliability criteria; power-law endpoint may depend on post-threshold rows, differs from isotonic by up to 351 s, within-tool subsample SD 26–57 s. Do not use smoothing-derived values for encoder/dynamics labels. Retain historical endpoint for fair v8 point comparison and evaluate isotonic and raw/adjudicated interval/censor alternatives. Raw threshold crossing can fluctuate, so define inspected below/above bracket under measurement-error assumption; if no defensible bracket, use graded annotation likelihood/uncertain interval or censor with a preregistered rule. A raw first exceedance need not equal true latent first passage. 
Raw labels are expert grades from tool photos. Training a vision head on those labels validates agreement with annotator/measurement protocol, not independent physical truth. Correlated annotator/vision errors can cause overconfidence. Acquire duplicate blinded grades, calibrated microscopy or independent metrology if possible. Without these, choose conservative noise prior, sensitivity, and describe "estimated annotated flank wear" rather than perfectly observed latent true wear. In sensor-only mode raw y is excluded as a factor at prediction. Measured-inspection mode must score before assimilation when evaluating current y and use separate future forecast queries.

Dataset domains:
- Nonastreda: ten tools, force ~1kHz, 512 labeled passes, chip/workpiece/tool RGB and force-derived spectral views; context mostly unknown; no interventions, no independent text. Distinct trajectories—not frames—are independent units. Mudestreda image identity/overlap unresolved; do not treat as new tool cohort without raw hashes and metadata.
- MATWI: official 1,663 measurements on 17 tools, repo 15 context combinations; group Set17 multiple inserts, dead/clipped Fz in sets04/05/06/10/11, Fx defects in sets12/16; final wear 45–450 µm, 5 censored in the particular fold-0 scope at 200 µm, do not report all 17 exact. Wear estimate 78.9 µm vs constant 73.5 µm in historical framing; first solve sensor/target incompatibility. 
- PHM2010: three labeled cutters c1/c4/c6, 315 cuts each as commonly documented; verify actual downloaded files and per-flute measurement; 50kHz signals; lack vision and language. Small sample descriptive only, no fake text/images. Not pool without common definition.
- Existing former main scores for recorded-operation endpoints are not interchangeable with threshold RUL. Reproduce v8 on same masks and landmarks, use distinct task IDs.

## 3. Causal architecture: SCM, inference graph, source DAG (three different graphs)

### 3.1 Physical structural graph G_phys

Nodes per tool and exposure:
- C_i static verified material/tool geometry/setup, C_k operating conditions (unknown flags).
- U_i tool susceptibility (random effect, unmeasured).
- W_k cumulative wear (µm), log r_i log of degradation-rate scale.
- Optional L_k physical cutting-load/resistance state (not force measurement), optional D_k edge damage (with verified annotation), temperature T_k not enabled without thermal evidence.
- S_{m,k} sensor/camera acquisition mechanism, M_{m,k} observation availability/policy.
- X^F_[k-1,k] time-series root, X^V_k tool image, X^A_k chip/work root, X^L report; y^ann training annotation.
- b threshold decision; T_b derived hitting exposure, not a parent of wear.
- Domain selection E affecting context/priors/acquisition mechanisms; no automatic invariance.

Time-unrolled physical edges (baseline):
C_i,U_i→r_i,W0; (r_i,C_k,Δs,W_{k-1})→W_k; W trajectory & C & S_F→X^F_interval; W_k & camera S_V→X^V_k; W, C and S_A→X^A_k; X^V and measurement process→y^ann; parents/source metadata→X^L; S/policy and possibly W→M (natural inspection selection); W history,b→T_b. At baseline C_i may enter r prior, not an unverified learned effect. X^F itself never causes wear; measured signal is an effect of physical load/wear. Optional L can cause future wear while prior W can modify L, unrolled to avoid within-slice cyclic ambiguity. No edge from future, labels, root ID or target threshold to degradation. No graph discovery changes lineage or chronology.
Causal meaning: structural equations assign distribution of effects of modeled *observation interventions* (sensor feed outage/delay) with physical degradation unchanged in simulator. They do not prove changes to cutting speeds cause specific wear outcomes in real data. Predictive comparisons cannot identify graph direction. Report assumed, observationally supported, and experimentally validated edges separately.

### 3.2 Source provenance graph G_src

A deterministic DAG (A_{pq}=1) if representation q depends on root p; transitive closure includes references, feature banks, spectra, summaries and cumulative text. Root IDs are not independence guarantees (shared physical parents and measurement residuals remain). For every query, construct disjoint active factor ownership over evidence roots. See section 6 for exact factor resolver.

### 3.3 Inference factor graph G_inf

Factorization for baseline x_k=(W_k,log r_i,ν_i) where ν_i contains optional persistent measurement nuisance, C known/missing prior:
  p(x_0:K,z_A | C) = p(r,ν,W0|C) Π_k K_k(W_k|W_{k−1},r,C,Δs) Π_g ℓ_g(z_g|x_origin(g),C,S_g,ν).
This is a calibrated likelihood for compressed observations, an approximation to raw observation generative law, not a free multimodal encoder posterior. For correlated evidence, g is a joint residual group, not individual duplicate roots. For interval observations, ℓ_g involves x_{k−1},x_k. For derived actually available reports, g represents covered root(s), not extra source. A factor over nonadjacent states is not an ordinary local update; for primary implementation split into origin-aligned clauses or abstain, or use explicit historical variable elimination as a separately validated extension. Observable posterior p(x_k|H_q) from summing/ integrating hidden history. Graph's bidirectional inference messages are not causal arrows. A GNN can be compared on the same features, not required for exact factor graph. New graph-based structure is explicit mechanistic topology plus source DAG plus delayed factor graph.

### 3.4 End-to-end architecture diagram

```mermaid
flowchart TD
    C[Known context and tool frailty] --> D[Positive stochastic degradation: W and rate]
    D --> F[Force interval observation]
    D --> V[Tool inspection observation]
    D --> A[Chip and workpiece observation]
    F --> L[Derived maintenance report]
    A --> L
    F --> E[Calibrated modality evidence]
    V --> E
    A --> E
    L --> E
    O[Acquisition quality and release events] --> E
    E --> G[Provenance ownership and factor compiler]
    G --> I[Asynchronous joint Bayesian posterior]
    D --> I
    I --> P[First-passage survival and uncertainty]
    P --> Q[Wear, rate, RUL and threshold risk]
```

Arrows to sensors before E describe the hypothesized data-generation relationships, not neural-network inputs. Arrows after E represent information flow; the physical graph, source DAG and computational factor graph remain distinct. Independent operator text, when actually collected, has its own measurement root rather than the two parent arrows shown for a derived report.

## 4. Module M1: physically constrained hierarchical degradation

### 4.1 Units and parameterization

Use s measured in ks and s_ref = 1 ks, with dimensionless clock Λ_c(s)=(s/s_ref)^c; numerically s already in ks. M0 c=1; M1 shared c>0. Initial candidates c∈{1,1.25,1.5,2}; c=1.5 motivated by the historical smoothing approach, no preferred selection based on exposed outer RUL. Include c<1 (e.g. .75) only in prespecified sensitivity with time offset/first-step continuity and physically reasonable early wear; derivative at 0 singular for unshifted c<1, process increment still defined. If considering unknown initial exposure (s_a), use (Λ(s)=[(s+s_a)/s_ref]^c−(s_a/s_ref)^c) with source justified s_a fixed or measured, not fit unconstrained alongside W0/c/r. For known real replacements reset state; for unknown edge switches fail chronology gate, not force same wear.

r_i has units µm per unit transformed exposure. Hierarchy:
  log r_i = μ_d + γ^T C_i + u_i, u_i~N(0,σ_r²).
  W_i0 ~ truncated Normal(μ_W0,σ_W0²; W0≥0).
  Δa_k = Λ_c(s_k)−Λ_c(s_{k−1})≥0.
  ΔW_k | r_i ~ Gamma(shape=Δa_k/κ, scale=κ r_i).
  W_k = W_{k−1}+ΔW_k.
For Δa=0 point mass ΔW=0. κ positive dimensionless process dispersion; (EΔW=r_iΔa, VarΔW=κr_i²Δa.)
The key stochastic equations in standard mathematical notation:

$$
\begin{aligned}
\log r_i &= \mu_d+\gamma^\top C_i+u_i,\quad u_i\sim\mathcal N(0,\sigma_r^2),\\
\Lambda_c(s)&=(s/s_{\mathrm{ref}})^c,\quad \Delta a_k=\Lambda_c(s_k)-\Lambda_c(s_{k-1}),\\
\Delta W_k&\sim\mathrm{Gamma}\!\left(\frac{\Delta a_k}{\kappa},\kappa r_i\right),\\
W_k&=W_{k-1}+\Delta W_k.
\end{aligned}
$$

Expected trajectory W0+r_iΛ(s); conditional mean instantaneous rate r_i c s^(c−1) in µm/ks for numerical ks. The random effect controls physical heterogeneity. Choose log rate distribution fit on source raw data, feature standardization only source, no learned tool ID. Nonastreda C empty; MATWI one-hot known materials plus log speed/feed/depth only with enough grouped support and strong shrinkage. Do not treat Taylor life equation as exact flank wear dynamics or assume signs under confounding. Compare context-free. Unknown domain context integrate prior; not invent settings or fit target coefficients.
Shape-scale chosen to avoid redundant α,β,r parameterization. Original Plan B α⋅ΔΛ, β_u equivalent α=1/κ, β_u=κ r_i. Process and measurement volatility not identifiable without more data/strong priors [L3–L5]; predefine κ grid using source raw fit, choose weak but physically justified priors, measure repeat annotation if possible. Do not fit κ, per-tool σ, full residual covariance and c freely from ten tools.

### 4.2 Prior fit and identifiability
Learn μ_W0,σ_W0 and μ_d,σ_r via raw training trajectories using integrated noisy state likelihood; first observations at s>0, not time zero. Fit W0 with broad nonnegative source prior; if no true fresh-tool calibration, use sensitivity/identification bounds. A constant offset b_im and W0 cannot be separately identified from a proxy: W0'=W0+δ, b'=b−δ yields same proxy distribution (subject to support). Repeated independent measurements, source calibration priors or known initial measurements needed to distinguish them; training grades help anchor scale, not perfect true W. Do not "prove" offset identifiability from prior shrinkage. 
Approximate long-window rate uncertainty: for two independent errors σ at endpoints, Var(ΔW/Δs)=2σ²/Δs²; correlated-error variance of the rate difference is (σ1²+σ2²−2Cov)/(Δs)²; persistent constant bias cancels but time-varying bias does not. Choose horizon defined in ks, ensure expected change exceeds noise and compare horizons. 
For linear model RUL≈(b−W)/r (convert to seconds). dRUL/dW=−1/r, dRUL/dr=−(b−W)/r², covariance term essential. Nonlinear drift mean-path diagnostic (s_*=[Λ^{-1}(Λ(s)+(b−W)/r)]); NOT expected first passage (nonlinear threshold of stochastic process); use distribution.

### 4.3 Candidate model ladder and fallback
M0 linear clock, static frailty beta. M1 nonhomogeneous transformed clock with shared c selected without smoothed labels; raw source marginal likelihood and future proper score compare. If difference negligible choose c=1; do not assume acceleration cures optimistic bias. M2 optional mean-reverting time-varying log-rate z_{k+1}=μ+(z_k−μ)e^{−λΔs}+σ_z sqrt((1−e^{−2λΔs})/(2λ)) ε, positive scaling r=e^z. Need sim recover rate vs drift and consistent OOF improvement. With rate changing across intervals common-scale gamma convolution property fails; use general transition and absorbing forecast. M3 optional state acceleration f(W,C)>0 bounded multiplying rate; no closed-form crossing, may double count c; require predeclared gate. Alternative shape for abrupt verified chipping compound-Poisson jump increments or change-point hazard; don't use if no labels. Wiener random drift/inverse-Gaussian (IT-003) is explicit comparator, nonmonotone Wiener paths not equivalent to cumulative wear; if gamma misfits, reconsider physical target or use nonmonotone measurement-health state separate rather than silently violating monotonicity. Check early/late residuals, prior posterior, saturation, process tails, micro-chipping episodes, mixed edge trajectories. 
Physics is a constraint on model family, not automatic causal identification.

## 5. Module M2: modality evidence encoders (frozen foundations, trainable small heads)

Do not train foundation models initially. Cache label-free encoders, only source-fit transformations. Use source fold min/max, robust MAD scaling, train PCA, quality calibration. No target normalization beyond documented instrument calibration. Shapes below are interface targets, to verify against actual `wp04` cache specification, not uninspected tensor guesses.

### 5.1 Force time-series F
Input native time interval [s0,s1], per-axis raw samples [L_native,3]; existing Mantis cached [3,4,256] including native 512-sample frames; physical bank [60], validity mask [60] plus channel mask [3]. Native time duration differs: 512 samples ~0.512s at 1kHz, ~0.32s MATWI, ~0.01024s PHM. Make transferable path separate: define windows in seconds and anti-alias low-pass to common documented bandwidth (candidate 0–400 Hz, resample to common 1kHz if Nyquist and actual sensors support). Normalize units/axis orientation and duration, do not make high-frequency missing information appear. Compute transferable physical features such as RMS, mean abs, skew/kurtosis if enough data, energy per unit exposure, frequency bands in Hz, ratios only valid axes, gap flags. Use native-band features only in within-domain or mapped adapter. Compare native existing cache and common physical bank. Keep acquisition rate metadata used for observation model, not lifetime shortcut. 
Initial per-token projection 256→16 (shared Mantis across 12 tokens), or source PCA. Masked time pooling separately per axis => [3,16]=48. Concatenate bank60 + mask60 + channel health3 + summarized relative reference stats (optional 16) + interval/exposure metadata 4 + context C/mask (dim <= 16 if known). Approx input dim =175–207 (document exact runtime). 64-hidden MLP + small 2-output head: for 175–207 inputs the exact dense-head count is 64d+64+128+2 = 11,394–13,442, plus 4,112 if the 256→16 projection is learned, for 15,506–17,554 total. With source PCA projection frozen, only the dense head trains. Not ≤5k by assertion. Low-sample alternative ridge or 32 hidden (~6–7k). Select source OOF. Heads output μ_F scalar µm and log s_F with softplus + floor. Use learnable quality calibration only after fit tool OOF predictions. If all channels invalid no factor. Partial axis masks and augmented corruption. Training label matching: pass-end y measured after pass, calibrate proxy to W at endpoint if aligned. If physical interval mean hypothesized, compare via bridge likelihood; not arbitrarily interpret endpoint-supervised readout as rate.

### 5.2 Tool image V
Existing DINOv2-S frozen [9,384] ROI CLS + 2×4 pooled patch descriptors. Shared source PCA/projection 384→16; preserve spatial patch positions; flatten [9,16]=144 or pool [16/32] with validity and ROI quality. Add scalar geometric measurements where real calibration available (e.g. worn land width in pixels, area ratio, registered edge displacement, focus, exposure, reflection, occlusion; physical µm only with scale). [144+8 quality +8 geometry + masks] → 32 or 64 hidden MLP → (μ_V, scale). A trained segmentation network needs real annotations (additional acquisition), not raw scalar wear alone; start registration with feature matching and calibrated ROI; segmentation with BCE+Dice if annotated. Recent image inspection methods use the depth-of-cut line/registration [L24,L25]. Compare DINO CLS/patch, simple geometry, relative early reference, and combined. Remain alert to visual artifacts (labels in image overlay, poses, differing B labels); never use image with future grading overlay unavailable to machine. 
Early reference: baseline only when genuinely released. If using z_t−z_ref, repeated differences share −ε_ref noise. Do not count as independent. Model shared nuisance or use absolute calibrated proxy and relative features as head input, with OOF persistent residual calibration. When early reference changes from mean of first observed passes, fix prefix-defined rule or re-evaluate stored features at release, never select future references using labels. First image y not equal W0.

### 5.3 Chip/workpiece source A (vision but distinct roots)
Existing 7 numeric summary stats (absolute/relative groups from maintenance-log code; verify exact feature field names, masks, lag). Use two separate root IDs chip and workpiece if actual acquisition distinct; under tiny data pool features into one joint factor to avoid overparameterized covariance. Initial [7 abs,7 rel,14 masks] 28 + quality 4 → width32 → (μ_A,scale); if actual dimensions differ freeze manifest. Textual representation of those stats is not extra root. Compare raw numbers, realistic chip/workpiece visual texture/registration, and text proxy at *equal available information*. Align originating pass, release by inspection after pass forecast. Direct stats are supported by the 18.8→14.4 µm development result and should be prioritized before expensive LoRA.

### 5.4 Text L (mandatory supported modality, not mandatory independent likelihood)
Frozen existing Qwen vector [1024] → source PCA 16/32 → 32-hidden head with proxy and scale or deterministic parse of numeric clauses (strong baseline). Split report into force-derived, chip/work-derived, context, genuine operator observation clauses; record originating root IDs and time. Default full dataset text contains no independent root; when raw descriptors available, select raw representation, no separate evidence update. If genuinely independent note, give root and same calibrated observation likelihood with bias/noise. If raw root unavailable but report released, use its proxy factor on source origin. If report covers multiple roots and clauses cannot be separated, select one representation for union only if it can be calibrated to a well-defined supported state or interval; otherwise default to abstain/drop. A general summary spanning nonadjacent historical states requires joint historical inference or state augmentation and is outside the core local-filter implementation. Do not assign the same summary to every state. If only some parents later arrive, replace the covered factor and re-evaluate eligibility; use separable uncovered clauses or retain the entire proxy instead of mixing overlaps (source priority fixed before outcomes). If raw source physically removed, text descendants invalidated/rebuilt; if merely raw feed unavailable but report independently accessible through its own feed, proxy valid. Real note collection: blinded operator notes time-stamped before access to labels/model and future notes, controlled vocabulary plus free text, document dependence on images/force, acquisition protocol and quality. 
A text encoder can outperform raw feature compression without adding independent information; compare equal parent availability. Repeated report generations are not new independent observations. 

### 5.5 Calibration and evidence distributions
Each head first predicts annotation y from observations (small discriminative compressed statistic). Do not directly label p(y|X) as p(X|W) or divide by prior without verifying assumptions. Define proxy z_m=μ_m(X), fixed after source fit. Conditional measurement calibration on source OOF predictions:
  z_m = h_m(W,C,S)+b_{i,m}+ε_{m,t}.
Start h_m(W)=a_m + λ_m W with conditional λ_m>0 only if supported; identity if calibrated wear unit. Fit source calibration against raw annotation likelihood (noisy labels) using independent source folds and sensitivity to σ_ann; estimation using y as proxy truth is approximate and must be acknowledged. One can optimize joint p(z_m,y|W) on source, but annotation from same images may share errors, so model covariance and compare independent metrology when collected. Quality-dependent scale (s_m(q)=s_{min,m}+softplus(g_m(q))), use OOF residual floor and low-rank calibration, no arbitrary scale collapse. Start Student-t ν=4 or 5 fixed, test Gaussian. Persistent bias b_i∼N(0,Σ_b) with shrinkage prior; base b=0 after calibration, optional nuisance ensemble subject to source evidence. Outliers robust; if clearly invalid mask it, not high confidence.
For a simultaneous residual group E with q observed root proxies z_E, define Σ_E=D_E R_E D_E where D diagonal calibrated scales, R shrinkage correlation from aligned OOF residuals, positive definite with floor. Multivariate Student-t log density (up to constants):
  logℓ= logΓ((ν+q)/2)−logΓ(ν/2)−(q/2)log(νπ)−0.5 log|Σ_E|−(ν+q)/2 log(1+e^TΣ_E^−1e/ν).
Use submatrix for observed subset (marginal t with same ν); learn low-rank/shared R not free full covariance on 10 tools. Use Cholesky solves, jitter reported. If correlated residuals across release times at same origin, refilter with updated joint factor or conditional ℓ_joint/ℓ_previous, never multiply joint plus previous. Across distant origins, persistent b scenarios or small autoregressive residual only if supported. Tempered likelihood ℓ^ω with ω source-fit is generalized Bayes if covariance unavailable; disclose. Deterministic duplicates must be removed structurally, near-perfect correlation not a reliable implementation of alias invariance.
Outputs each head fixed at query: proxy scalar z, scale, valid flag, quality, calibration version, covered roots, origin interval. Calibration separate from model output trust.

## 6. Module M3: provenance and asynchronous graph compiler

### 6.1 Event ownership, late updates and source intervention
For query q, derive ledger of released events; compute transitive closure of root parents including early reference dependencies. Factor IDs are stable hashes of root set, origin, processing/calibration version. Reference dependencies are shared nuisance, not separately counted as new measurements; ownership tracks newest primary observation root and shared reference bookkeeping. At all times active factors represent an admissible set of nonduplicated evidence (joint group can own multiple roots). Rules:
1. Prioritize calibrated raw observation factor over deterministic proxy when both available, as preregistered source policy (not true label informed).
2. If raw factor absent and proxy covers visible independently released report, create proxy factor. If new raw arrives, remove prior proxy, construct revised factors, re-evaluate uncovered clauses; refilter from earliest affected origin.
3. If force-derived report physically hidden, remove/rebuild every descendant including cumulative histories and cached reference-dependent features; if report channel alone missing, keep raw roots. Distinguish source-level outage vs representation/feed outage.
4. Force overlapping windows from same continuous pass are one root/joint factor. JPEG duplicate, derived scalogram and spectrogram same signal root; no stacking factors.
5. Every quality-invalid input mapped to null factor. No learned value imputation presented as evidence.
6. Origin release order must ensure pass-end query cannot use inspection that arrives afterward. When late data arrives at a future query, revise current posterior using refilter; do not revise prior saved predictions. 
7. For interval bridge factor observe W dynamics over interval, use ∑_{xprev} p(xprev)K(x'|xprev)ℓ_interval(xprev,x') before marginalizing; if actual head endpoint calibrated, use endpoint likelihood. Multiple delayed interval factors require replay from preceding checkpoint/interval origin. Long-delay data fallback full released-history replay, with bounded max latency explicitly logged if real-time constraint.
8. Natural missingness could be informative (inspection triggered by wear), but using frequency as health evidence may be environment shortcut. Default no p(M|W) factor; test only if policy known and source support; stress exogenous outages separately. Missing factor absent does not mathematically guarantee larger marginal variance every time, evaluate calibration across scenarios.

### 6.2 Computation and interfaces
Event graph query pipeline: source event→validation→feature cache→calibrated evidence→lineage resolver→chronological physical factor list→posterior filter→forecast→immutable output. At time t only prefix available. Reference/cumulative log variants must be recomputed under root removal; audit precomputed `maintenance_log` variants rather than assuming leakage. Expose trace root IDs, factor replacements, affected checkpoint, observation scale and version. 
Data source ledger distinct from repo protected RCA ledger; do not mutate old artifacts. Event graph compiled from timeline + provenance and optionally physical edge mask. No gratuitous GNN: exact/local probabilistic inference on known graph; comparative learned fusion GNN can be included as noncausal baseline.

## 7. Module M4: Bayesian state inference and corrected numerical implementation

### 7.1 Core filter
State grid index p=(w_j,z_l), z=log r with source-only bounded prior range; optional scenario index a for persistent biases. W grid start at 0, bin width initially test 2.5→1→0.5µm, upper bound at source supported conservative range with overflow and explicit posterior tail; 0.5 to 400µm =801 bins, 31 log-rate bins ~25k states, optional 8–16 bias scenarios ~200k–400k. Not promise cheap: benchmark cached FFT/convolution and memory on CPU/Ruche. Initial grid of 128×21 from Plan C may be insufficient as numeric check showed; choose via convergence before RUL. Rate quadrature log-space with prior bin masses, not uniform posterior. Extend range before final run if tail mass large on source, report OOD tail on target. Full inference may continue beyond threshold except actual replacement; absorption is for forecasting branch.
  P^-_{j,l,a}(k) = Σ_p K_{pj}(Δa_k,r_l) P^+_{p,l,a}(k−1).
  P^+_{j,l,a} = ℓ(z_obs|w_j,r_l,b_a)P^-_{j,l,a} / Z.
Use logsumexp/float64 reference; convolution probabilities clamp only minute FFT roundoff, mass tolerance report and overflow explicit. Compute rate/bias scenario posterior weights, wear posterior moments and joint correlation. Static r never transitions M0/M1. Optional dynamic z transition tridiagonal/local or checked Gaussian discretization, no free PF degeneracy. 
Clock propagation uses Gamma scale fixed within each r and context stratum; conditional semigroup exact continuous (sum independent Gamma same scale). Projection introduces numerical diffusion; regroup zero-information intervals and compare.

### 7.2 Moment-preserving transition construction
For uniform grid spacing h and continuous nonnegative increment X~Gamma(a,b_s): let p_n=P(nh≤X<(n+1)h), m_n=E[X 1_{nh≤X<(n+1)h}]. CDF F_a and truncated moment:
  p_n=F_a((n+1)h)−F_a(nh).
  m_n=a b_s [F_{a+1}((n+1)h)−F_{a+1}(nh)] (CDFs at same scale).
Linear projection: assign upper node (n+1)h probability (m_n−nh p_n)/h, lower node nh the remaining p_n. Thus expected increment preserved conditional on each bin (except accounted tail), weights nonnegative. At Δa=0 use identity; do not call Gamma shape zero. Convolve fixed-rate grid by kernel; reach overflow rather than discard. This is moment-preserving, not exact distribution: projection adds variance. Check mean and CDF at 5,2.5,1,.5 µm (see performed tests); use analytical semigroup and survival against refined grid, tolerances e.g. <1% CDF sup at relevant thresholds and <10 s median RUL difference on source query validation. Do not set tolerance after outer. Small-step remapping still shifts distribution, use fewer propagation steps at no-information times or alternate quadrature. PyTorch Gamma CDF gradients in shape often unavailable: fit κ,c in separate source-grid optimization, hold shape fixed during head learning or validated quadrature. Never silently detach needed gradients for advertised end-to-end dynamics. 
For nuisance scenario a sample b vector from source prior (Sobol 8/16/32 fixed; weight by posterior throughout same tool, not resample biases independently at each visit). Scenario approximation can be inaccurate; compare base b=0 and validate recovery on simulation; prior confounding. If grid computationally infeasible/synthetic convergence fails, use sequential Monte Carlo/conditional parameter inference with ESS=1/Σw², systematic resampling below N/2, parameter rejuvenation (resample-move MCMC conditional on observation history or validated particle learning), N=500/2000/8000 sensitivity. An ordinary bootstrap PF over static rates degenerates, even Gaussian bias Rao-Blackwellization does not fix lineage impoverishment [L6]. Particle update with Student-t and arbitrary correlations not simply exact conditional Gaussian, require scale-mixture augmentation or approximate filtering. No claim exactness of finite particles. 
Checkpoint origin index by tool; all factor revisions causal in availability time. Recompute immutable prior snapshots only current forecast; cache origin/generation and use prefix hashes.

### 7.3 Uncertainty and inference quality
Posterior spread over W/r expresses modeled uncertainty, not coverage guarantee. Add cross-fit seed/ensemble sensitivity (posterior predictive mixture of source-training models), avoid mixing held-out labels. Separate measurement noise, process volatility, rate uncertainty, persistent offsets, model misspecification. Calibration OOF raw wear and future survival; residual autocorrelation/heteroskedasticity; test posterior predictive increment distribution. For completely unavailable data return fleet prior + time propagation conditional on known exposure, flag insufficient evidence and no false precise output. Flag unsupported context or measurement distribution using source-only support distance (Mahalanobis shrinkage/quantile) without claiming that distance guarantees reliability.

## 8. Module M5: coherent first-passage survival and actionable outputs

Define (T_b=inf\{s':W(s')≥b\}) and H= max(T_b−s_q,0) in ks. For monotone W and fixed r,c, conditional survival (P(H>h|W_q=w,r)=1(w<b)F_{a(h), scale}(b−w)), with shape (a(h)=[Λ_c(s_q+h)−Λ_c(s_q)]/κ), scale κr; F is regularized lower Gamma CDF at positive difference (h=0: identity alive indicator; do not evaluate zero shape). For an arbitrary posterior mixture with p_{j,l,a}, 
  S_b(h)=Σ_{j,l,a} p_{j,l,a} 1(w_j<b) P(Gamma(a(h),κ r_l)< b−w_j).
Equivalently, for the fixed-rate model:

$$
S_b(h\mid\mathcal H_q)=\sum_{j,l,a}p_{jla}\,\mathbf 1(w_j<b)\,
P\!\left(\frac{\Lambda_c(s_q+h)-\Lambda_c(s_q)}{\kappa},
\frac{b-w_j}{\kappa r_l}\right),
$$

where P is the regularized lower incomplete Gamma function for positive shape and argument.

This is exact conditional on continuous Gamma model and fixed rate/context, approximate only because posterior integration is discretized/estimated. If future C changes scale across intervals, Gamma sums generally not Gamma. For time-varying z, changes in scale or W feedback, propagate transition to absorbing b, integrate alive mass; forecast only branch absorbed. For jumps, same threshold concept if monotone, different transition. If no operation schedule supplied forecast under explicit continuation of current/reference rate scenario; RUL is remaining cutting exposure, not wall time. 
If alive status verified at landmark, condition posterior on W<b and use normalized S(0)=1; if not, forecast includes atom at zero with P(W≥b). Retrospective evaluation pre-event landmarks are selected by labels only for fair comparison, no alive info into sensor filter unless physically available. No assumption elapsed time can be negative. 
Expected RUL (E[H]=∫_0^∞ S(h)dh) when tail negligible, report median and q05/q10/q50/q90/q95 via CDF inversion; for constrained finite horizon Hmax report restricted mean ∫_0^Hmax S plus unresolved tail mass, don't artificially treat Hmax as failure. For thresholds 90/110/130 observed quantity same, S_90≤S_110≤S_130 at each horizon; crossing time ordered. Threshold sensitivity is one tool, not three independent trajectories. Numerical integration h grid start 30–60s or adaptive; verify finer convergence, quantile crossing ordering; time conversion ×1000 to seconds.
Risk P(H≤h)=1−S(h); warning example q10≤300s or risk≥policy p, threshold chosen only on source false alarm/lead-time tradeoffs. Not safety guarantee or automatic replacement control. Operational evaluation per tool: earliest warning lead, false early alarms, missed warning, margin, and cost-based decisions only if user gives cost matrix. Compare elapsed policy, same decision rule and available input. No arbitrary late penalty to create optimism; monitor interval score and behavior.
Outputs JSON: `query_id, model_hash, roots, origin/release, current_s, E_W, W_q05,W_q95,E_rate, rate_interval, Cov(W,r), RUL_mean_or_RMST, median,q05,q10,q90,q95,S(horizon), threshold, scenario, alive_condition, uncertainty_flag, tail_mass, compute_ms`; model path explain where evidence arose, not individual physical root cause.

### Endpoint likelihood / censoring
Training event reference T in (L,U] relative to absolute s, known alive at landmark: ℓ=S(L−s)−S(U−s) with limits clamped to ≥0 as appropriate and explicit convention for point mass at zero. If L<s<U and alive known, use 1−S(U−s) (assuming no event before s). Right-censor at C: ℓ=S(C−s); no extrapolated failure target. Historical exact smoothed event label discretized in finite exposure bin for probability mass, report MAE as separate compatibility metric. Raw interval likelihood is preferred only for defensible intervals; noisy ambiguous crossings have explicit status or widened interval. 
Use stable logdiffexp: log(S_L−S_U)=log S_L + log1p(−exp(log S_U−log S_L)), handle zero/impossible events (tiny floor only numerical, report rate; no silent invalid likelihood). Censoring may be informative if operation stops due to wear or policy, use sensitivity/conditional stopping model when documented; no assumption independent censoring solely because files end. 
Do not double-count raw grades, power-law endpoint derived from grades and repeated nested horizons as independent joint evidence: stage-wise composite criterion; main dynamics raw grade only, event likelihood as supplementary training scoring source landmarks or direct baseline, with weights/tool normalization. 
Do not use the historical neural mixture and physical first passage as separate unconstrained outputs within HCDG. A1rwWF's two-forecast design retained only in comparator. Direct discrete hazard baseline h_j=σ(g(H_t,j)), S_j=prod(1−h_j) with interval/censor likelihood; no incompatible endpoint training.

## 9. Module M6: causal discovery, optional mechanisms and diagnosis

Core graph is specified physically. Discovery extension must answer whether a candidate observed parent adds transferable rate-predictive information, not force a large DAG. Every discovery experiment occurs in inner training only. Mark results exploratory unless independently justified/validated. 
### 9.1 Observed discovery variables and preprocessing
Start 5–8 nodes, not 15 in tiny data: known Δs and exposure s, per-pass force RMS/ratios with mask, chip/work numeric descriptor, calibrated tool-image proxy, raw training annotated wear and longer-gap increment; context speed/feed/depth/material only MATWI after support audit; optionally early baseline and timestamp quality. Do not mix point wear vs force interval with unclear lags. Use regularized physically defined exposure windows and disclose interpolation; PCMCI assumes a meaningful lag grid; irregular windows/gaps → restrict consistent-grid subset or use lagged physical-time model, masks and sensitivity. No future-derived detrending, fit exposure trend on source, compare raw-level and residual/difference discovery; conditioning on common time or monotone trend may remove a true mechanism or induce bias. No future graph nodes, no sensor observation directly causes wear, tool identity not manipulable treatment, never infer directions involving labels as physical variables. Wear grades proxy true state. If using observed load covariate measured during preceding interval, may be predictive of later increment without physical causal identification.

### 9.2 Algorithms (in increasing complexity)
a) Physics-specified candidate G0 W+r; G1 physical load affects observation only; G2 latent load → future wear (with lag), G3 lagged feedback W→L→future W; no force reading itself as direct treatment. Compare simple measured lagged covariate vs latent optional. 
b) PCMCI+ [L17] for lagged/contemporaneous conditional independence under causal sufficiency/faithfulness etc; J-PCMCI+ [L18] accounts for context with assumptions across trajectories; LPCMCI [L19] allows latent confounding under its assumptions. Use partial correlation as initial tests; nonlinear GPDC only when simulation power. Tool grouping and within-trajectory serial dependence respected: block bootstrap/residual block permutation within relevant null, whole-tool resamples for stability; simple shuffling whole tool IDs does not generally calibrate conditional p-values when exposure/context differ. FDR correction on allowed edges or report descriptive selection frequencies. PAG/CPDAG equivalence and ambiguity retained. 
c) Invariant causal prediction [L20] tests conditional distribution of response across environments, requiring stability of target mechanism under considered interventions; not ensured when materials/tools alter wear dynamics. Evaluate invariant predictive parents separately from causal parents. Environments defined by physically valid conditions not random IDs; few support combos → no inferential claim.
d) Sparse structural network: observed next-node regression X_j(t)=f_j([A0_{ij}X_i(t),Σ_ℓ Aℓ_{ij}X_i(t−ℓ)], context,Δs)+ε_j. Strong allowed-parent masks B; A=B⊙ω, zeros forbidden; continuous weighted adjacency for DYNOTEARS-style penalized objective
  L_graph = Σ_tool normalized Σ_t,j −log p_j(X_j|parents) + λ1||A||_1 + λ2||θ||² + λ_D h(A0)+ρ/2 h(A0)²,
  h(A0)=tr exp(A0⊙A0)−p.
Lags form DAG in time even with reciprocal lagged directions. [L21,L22] DYNOTEARS is linear baseline, Rhino nonlinear with stronger assumptions; start sparse linear model, 1×16 or 32 MLP only if enough data. Check acyclicity after thresholding adjacency and graph equivalence; no DAG claim solely from approximate penalty. Score group held-out likelihood and increment error versus G0. G_NN optional compare graph model with fixed topology and matched parameter budget, not force continuous adjacency.
e) Latent CRL (TDRL, LEAP, multi-view CRL, sparsity principle and 2026 latent partial causal model [L12–L16]): research-only simulation, proven identifiability assumptions (invertibility, partial observation, temporal shifts etc.) not established on derived text and ten short histories; no claims of recovered latent physical mechanisms. 

### 9.3 Power, stability, controls and admission criteria
Generate known SCMs at actual group sizes, gaps, sensor correlations, censoring, context confounding, latent load, time trends and log dependence. Simulate multiple plausible generators (not just fitted model), held-out parameter settings and neighbors with no edges, use at least 100 seeded replicates if feasible; measure adjacency precision/recall, orientation precision/recall, structural Hamming distance/equivalence, and false-positive rates under null, interval. Suggested engineering screen median precision≥.8, recall≥.5, low false-positive under null, 80% block-resample stability (thresholds preregister; not proof), expected sign/direction under permitted assumptions. Stable false correlations possible. 
Negative controls: permute source root identity within matched context blocks and preserve exposure schedule; random placebo variables with matched autocorrelation; reverse time as sensitivity (reverse series can still have lagged dependence, so do not insist every lag disappears); remove source effect in known SCM, check predictions. Test hidden confounding and missingness-dependent selection; evaluate without detrending vs detrended. Report discovery failure as exploratory negative, no G_disc in primary. If a candidate helps held-out predictive likelihood, it becomes a *predictive* graph augmentation not causal validation. New controlled experiments (vary load/speed with randomized/repeated conditions and independent measurements) needed to establish causal effects. 
Graph-discovery selection and rate model trained within source scopes. Do not use outer per-tool correlations or optimize graph labels from test. Source physical graph unchanged if discovery fails.

### 9.4 Optional physical mechanism states and losses
**Cutting-load/resistance L**: force measurement affected by wear, operating load, sensor. If separate known context/independent measurement permits, model
  L_k−μ(C,W_prev)=φ[ L_{k−1}−μ(C_prev,W_prev)] + σ_L ε,
  log rate multiplier=β_L(L_{k−1}−μ_ref), bounded; force proxy becomes p(z_F|W,L,C,S), photo anchors annotated W, chip/work maybe helps. Use 1D small latent quadrature/particles rather than enormous neural state; φ source tuned, β shrink to zero. Require independent anchor or structural restrictions and synthetic identifiability; photo W alone does not identify physical friction, and a flexible latent is rotationally/unidentifiably confounded. Name "load-related latent nuisance" absent direct physical calibration. Train via integrated state likelihood + actual measured load supervised NLL if available, no fake friction labels.
**Damage D**: only if actual per-edge chipping/damage annotations and identity available, binary/ordinal state transition with logit hazard conditioned on physical history, or compound-Poisson jump increments if verified; BCE/ordinal likelihood on annotated damage with mask; test additional predictive value and avoid double counting same tool photo labels. On Nonastreda no label, keep off.
**Temperature T**: no validated thermal time series, not identify from speed; leave out. If infrared/thermocouple collected, add energy-balance-inspired latent and sensor likelihood, supervised NLL. No fabricated auxiliary target. 
**Context and scenarios**: observational conditional prognosis under known settings possible; causal counterfactual predictions require identified structural model/exogenous distribution, overlap, and intervention validation. Do not use backdoor adjustment solely based on domain IDs or call `do(speed)` identified. Synthetic do(M=0) is measurement intervention and validates invariance of simulated physical states. Independent evidence contributions measured by source deletion/replacement and difference in posterior/log-score at same query; Shapley over available independent roots optional, not causal physical root cause. Provide model-path explanations ("force proxy and long interval shifted posterior rate upward"), not inferred real causes ("friction caused failure").

<a id="losses"></a>

## 10. Training losses in full (and why not all eight original terms)

All training labels raw y from fit tools only; model inputs history-only. Targets future y may supervise predictor but not enter history. Each component normalized within-tool then across tools; per-tool sampling and gap-pair weights to avoid long trajectories dominating; if interval events at repeated landmarks or nested thresholds treat as composite, no independent likelihood claim. Define standardized error u=(y−μ)/s_y, fixed training-only s_y for Huber; NLL includes log scale. Use finite positive scales, report any floor. Monitor and validation tool never used to train heads during inner rotation. 
**L_head** per modality Student-t NLL:
  L_head = (1/N_tools)Σ_i mean_{j valid} [ logσ + const(ν) + ((ν+1)/2) log(1+(y−μ)^2/(ν σ²)) ],
where const=0.5 log(νπ)+logΓ(ν/2)−logΓ((ν+1)/2). Use Huber/ridge baseline. This is discriminative prediction of annotation, not measurement likelihood until calibrated separately.
**L_pair** (wear differences): Huber_δ([(μ_j2−μ_j1)−(y_j2−y_j1)]/s_y); sample 2,4,8 passes plus fixed exposure bins 200/400/800s or training support, valid origin-aligned pairs; source masks and shared reference correlation; pair head may use both *released* observations in online rate evidence, but train each individual μ independently; when integrating pair as observation factor, do not multiply independent level and pair factors derived from same roots. Prefer auxiliary training only, or explicitly replace level factors with joint temporal likelihood. Huber δ=1–2 standardized initial; σ_y source robust spread. Rate target finite-difference/Δs only with sufficiently large Δs; no smoothed all-life derivatives as labels. 
**L_geom** if true pixel masks: BCE(logit M,M*) + 1−(2 Σ p M*+ε)/(Σp+ΣM*+ε), plus calibrated physical width loss if known. Disabled without masks. 
**L_dyn**: −Σ_i log∫ p(W0,r|C) Π_k K_k(W_k|Wprev,r) Π_raw p(y_k|W_k) dW dr (source raw only; y likelihood Gaussian/t with annotation noise prior and sensitivity). Fit κ,c grid and hierarchy via marginal likelihood or MAP, e.g. log σ_r prior weak shrinkage, not broad free overfitting. Zero-dose label measurements same exposure correlated if repeated grades; estimate annotation reliability when repeated. 
**L_w**: −log Σ_x p(x|H_q) p(y_q|W). Query y withheld from filter. Because y may share image error with source proxy, evaluate agreement and test alternate residual model; do not assume independence verified. For measured inspection mode use before assimilation/future score.
**L_future**: −mean_{h in fixed source horizons} log Σ_x p(x_{q+h}|H_q) p(y_{q+h}|W), no intervening observations, align actual times; if nearest label within tolerance preregister tolerance; score actual gap, don't invent interpolated y. 
**L_event**: interval/right-censor NLL from section 8. Multiple landmarks and thresholds dependent, normalize total weight per tool. Primary threshold 110. Additional thresholds sensitivity, not train on all as independent examples. 
**L_graph**: section 9 masked sparse graph score only optional discovery stage.
**L_diag**: masked BCE/ordinal NLL only for actual load/damage/temperature labels if acquired. 
**L_reg**: AdamW weight decay, shrinkage priors on hierarchy and observation covariance, soft minima on scales; not additional "causality" loss. 
**L_cal** post-fit source-only quality-scale recalibration optimize predictive log score or interval Brier, never on target test. Robust proper scores and separate empirical coverage.
**L_intervention** no physical intervention loss on current data. Synthetic measurement intervention consistency test, structural ownership enforced not differentiable arbitrary penalty. Optional robust duplicate consistency residual |p_alias−p_original|_1 as unit test must be exactly zero within tolerance, not just optimized.
**L_textdistill** optional source proxy train z_L to mimic raw-source compressed evidence when proxy-only regime; same labels/roots available. Distillation error MSE or Huber plus calibrated residual likelihood, never adds simultaneous raw and text factors. 
No ELBO necessary for low-dimensional exact/grid state marginal; if optional latent CRL/particle variational model is tested on simulation, ELBO=E_q[log p(data,state)]−E_q[log q(state|data)] with negative objective and explicit q, no q smoothing at runtime. Avoid generic graph/invariance objectives as decoration.

Stage-specific proposed objectives: 
S1 heads L_head + .2 L_pair + L_reg; geometry optional separately.
S2 physical prior L_dyn+L_reg; estimate κ,c fixed before joint.
S3 source calibration OOF robust residual model with sparse correlation, choose calibration only from OOF fit tools; score source monitor.
S4 inference frozen, no learned fusion parameters other than declared scales/priors; run ablations.
S5 optional end-to-end L_total=L_w+.5L_future+.5L_event+.1L_pair+L_reg after per-term normalization; event weights {0,.25,.5,1} small predeclared candidate, pair {0,.1,.2}, avoid full factorial search; actual numerical weights provisional. Do not retune γ,c,σ_ann, covariance and heads all together on ten trajectories. If event term improves smoothed endpoint but worsens raw wear/interval calibration, keep simpler likelihood physical model; disclose label tautology. 
S6 graph discovery optional L_graph separate, diagnosis true labels only; if structural covariates pass predictive and identifiability gates integrate then recalibrate. 
S7 final source-only refit and locked evaluation, no tuning test. No contrastive/adversarial DG loss until proved helpful. Model classes, interventions and losses do not imply novelty by themselves. 

## 11. Cross-dataset and robustness strategy

### 11.1 Selection diagram and transfer
Domain E can alter p(C), p(U), dynamics parameters, measurement functions h_m, sensor availability, annotation quantity, endpoint definition. Share positivity/monotonic physical form only if common target, not all rates or sensor mappings. Domain-specific r prior c/κ when source supports; common-physics form with conservative shift sensitivity. Reject unconditional invariance of force/wear. For strict source→target use only source-fitted feature transforms, priors, frozen heads and calibration, known deployment sensor metadata, source common frequency/units and comparable wear definition; no target scaling fitted on entire trajectory. Unknown target context integrate broad source prior and OOD flag; no guarantee. If two datasets have different lifetime threshold and wear statistic (max per flute vs average vs flank grade) do not pool errors; map using physically verified equivalence or separate analysis/unsupported.
- Within Nonastreda same 10×4 nested protocol (all historical development). 
- Within MATWI leave-tool and held-condition groups, 200 µm only if compatible, censored survival, group Set17, inspect raw wear quality and source transfer first. Conditions confounded; report support by train/test overlap. 
- PHM2010 locked sensor-only descriptive test, 3 tools, exact label quantity and threshold preregistered. Use no other cutters as labeled by accident. 
- Strict zero-shot cross-domain common modalities; MATWI→Nonastreda and reverse directional, no held-out labels or unlabeled target full-life stats. No independent text matching where unavailable. 
- Few-shot: 1/2/4 distinct target TRAIN tools to fit calibration slope/scale and prior (subject to count; PHM limited), separate test tools, report target labeled budget. Compare equally budgeted regression/fine-tune baseline. Online measured-inspection prefix mode: same held-out tool given fixed number of early genuine measurements, separate regime, all future raw labels hidden.
- Unsupervised target adaptation optional only separate target training streams/prefix, not zero shot; compare common source-only ERM/CORAL, no target selection. 
- No claim physical treatment transportability without documented common support, mechanisms and identifying measurements. DomainBed strong ERM [L27] and causal transportability literature [L26] require actual selection protocol.
- MATWI and PHM trajectories seen in earlier experiments are not automatically "untouched"; maintain exposure ledger per dataset tool, task, feature and outcome. Truly confirmatory = no model/design sees evaluation outcome ahead of lock, independent prospective cohort strongly preferred. Historical outer split re-run is exploratory even if training isolates tool.

### 11.2 Robustness scenarios (paired with A under identical info)
Separate natural outages and synthetic ones. Reuse 88 registered wp05 views if verified by manifest; if changing views assign new scenario IDs and run both A and HCDG. Natural masks no hindsight. Perturbation families: all-clean, drop root/representation independently, 10/30/50/70% missing, complete force/tool photo/chip/log feed loss, 1/3/5/10-pass bursts, delay 1/3/5 passes and variable release, jitter uncertain durations, gain/offset/clipping and channel failure, native resampling with anti-alias, visual blur/occlusion/illumination/pose, text omission/contradiction, derived log survives feed loss but not physical source removal, same root repeated aliases, correlated noise and unknown persistent offsets, prolonged no evidence. Sample severities from source quality data when possible, synthetic otherwise. Stress combinations with fixed seeds, matched exposure landmarks, declared natural missingness. No artificially identical independent masks if root dependency forces descendants. Negative control duplicate pushes posterior exactly unchanged; delayed update refilter equivalence; same-origin same-event-order permutations should yield same final joint posterior where independent/conditional likelihood exact.
Report tool macro clean MAE and mean/worst view MAE, severity curve normalized by clean and elapsed, late bias, coverage/width, log score, risk calibration, recovery latency after data returns, per-source root utility and runtime. Unavailability must not be hidden by prefilling observations. If missingness model improves one policy but transfers poorly, disable. Calibrate using source tool-level scores; with n=7 calibration groups at 90% ceil((7+1)*.9)=8>7, simple split conformal yields unbounded interval. Hierarchical conformal exchangeability [L28] does not guarantee coverage under domain shift. Present descriptive intervals, source OOF calibration, coverage by tool, state uncertainty adequate/insufficient flags. Don't promise 90% coverage per tool. Define predicted-risk bins for online policy; true life thirds only diagnostic, no state-aware threshold learned from true future life.

## 12. Training protocol, implementation configuration ladder and computational plan

S0 (preparation): pinned commit/version manifests and hashes, comparison rerun environment, group split, threshold endpoint and availability audit. Corpus and raw labels separate. Freeze caches by encoder revision, route fit-specific PCA/calibration; root closure tests. Ground truth joined only to locked predictions for evaluation. Resolve reviewer precision/leak flag, environment test failures before claiming fair improvement. 
S1 (heads): frozen Mantis/DINO/Qwen, precompute cache once from causally available roots (reference-dependent features when released). Fit ridge baseline then small 32/64 MLPs, PyTorch AdamW 3e−4, decay 1e−3, 5 epochs warmup, <=60 cap, patience 10, tool-balanced mini-batch 2–4 tools×8–16 valid landmarks/pairs. Fit budget based on source inner tools, 3 fixed seeds e.g. 0,1,2. Source monitor tool early stopping; no OOF validation used as training target. 
S2 (dynamics): source raw labels only integrated Gamma likelihood; candidate c and κ, prior μ/σ. Source group CV raw marginal likelihood and future proper score; fixed c=1 baseline. Validate initial W, rate, process-volatility/noise recovery on simulated trajectories with sample sizes and realistic noise. No parameter tuning based on historical outer score. If identifiability poor fix parameters from explicit prior or simplify.
S3 (calibration): source-only cross-fitting of head proxies (leave-fit-tool-out; match head feature/scalers trained on only other source tools, early-stop on permissible monitor); OOF residual calibrator (slope, scale, correlation shrinkage and nuisance), avoid refit distribution mismatch by source-monitor checks. Training annotation noise sensitivity 5/10/20µm illustrative unless estimated from repetitions; not asserted actual σ. Heads on full fit set after OOF calibration, calibration version frozen.
S4 (graph inference): baseline M0 no nuisance, compare time-transformed M1, robust t, lineage, delayed origin refilter, then low-rank scenario bias/covariance. Evaluate raw grade prequential and oracle sparse measured-inspection separate diagnostic. Compute analytic/FFT tests, runtime/CPU, compare conservative Gaussian or particle alternative only if needed. No gradient necessary for primary Bayesian update; train heads separate. 
S5 (optional fine tuning): differentiable calibrated grid or verified filter, freeze shape parameters, lr 1e−4 (or 1e−5 after pretraining), 20–40 epoch cap (heads 10–20), gradient clip 1, chronological whole-tool or checkpoint chunks, masks realistic, source monitor proper score. Recalibrate OOF/monitor after any joint change. Don't let gradient use future labels as input or hidden report parents. Compare simpler staged model, stop if source gains weak. 
S6 (optional graph and transfer): synthetic power test; source-only observed graph discovery under allowed physics; compare predictive candidate graphs. Context/no-context; common/native features; cross-dataset protocols. Optional true mechanism states only under independent data. Do not use outer nonastreda labels to pick features or model. 
S7 (refit/eval): use historical v8 10 outer LOTO ×4 inner rotations (7 fit, 1 monitor, 1 validation, 1 outer excluded). All competitors same scopes, source masks, endpoints, landmark times, seeds and tuning budget. Source selection locked architecture/loss/hyperparams and median monitor epoch, refit on 9 permitted training tools; calibration crossfit source only, no test tool labels or final length. For expensive encoders cache once, no fine-tune initial. Ordinary group calibration small-n; distinguish source fit/monitor/validation from calibration and cross-fit assumptions. 
Configuration ladder:
0 prior-only (Gamma M0), 1 F only/level + joint W/r, 2 V, 3 A raw numeric (primary three physical roots across two modality types), 4 L proxy/independent text with provenance, 5 nonlinear clock, 6 robust correlations and persistent residual (if supported), 7 delayed-source resolution (always required for actual delayed reports; carry-forward comparator only), 8 context transfer, 9 optional graph/latent load. Structural provenance/timing correctness not optional in main; disabling only diagnostic ablation. Train each step on matched source folds; select minimum predictive model passing gates, not maximal complexity. 
Approximate parameters: frozen encoders no training; 3–4 compact heads/ridge configs typically several to ~40k trainable depending input dims; under ~350k old A family target; compute actual via sum trainable parameters, do not claim exact 15k. Grid memory scales O(N_W N_r N_bias); FFT propagation O(N_r N_bias N_W log N_W), cache kernels by unique Δa/r,c and reuse; delayed replay worst-case O(events²) but each tool ≈40–60 passes, test wall clock and cache. Avoid allocating dense matrices with all nuisance combinations. Debug CPU then GPU only if needed, Ruche for cached feature extraction. 
Indicative milestones (not promised): 1 week G0 integrity/simulation; 1–2 weeks source head/measurement and oracle diagnostics; 1–2 weeks filter/survival/source ablations; 2–3 weeks full 10×4 folds + transfer; 1–2 weeks analysis. Prospective data collection separate. Time constrained: minimum publishable experiment = HCDG core plus source-aware ablations, no optional graph discovery if underpowered.

<a id="experiments"></a>

## 13. Experimental matrix, metrics, and gates

### 13.1 Baselines (strong, not strawman)
A v8 raw A1rwWF and **A1rwW+M3** (strongest development comparator), A1rw/A1rwW, elapsed/KM and constant survival, ridge usage+force, same compact heads direct RUL regression, direct discrete survival censor-aware, robust shrinkage slope extrapolation on same proxies, linear/smoothed rate conventional, measured-inspection IT-003 random drift on matched v8 scopes, measured-inspection HCDG (different access, diagnostic not guaranteed upper bound), linear gamma prior-only, wear-bin constrained CT-HMM comparator (no change to A), independent naive PoE same heads, carry-forward masked GRU/GRU-D (optional GRU-ODE-Bayes), learned multimodal GNN or attention matched param/info, pooled ERM and budget-matched few-shot adapter. Use common task, seeds, exposure query set and same censor assumptions. No comparison outer raw 503 vs inner 456 as if fair. Report all retrained folds/seed mean and raw historical values as context.

### 13.2 Minimum ablation sequence
- Isolate clock shape c, frailty r vs fixed fleet rate, robust likelihood vs Gaussian, dynamic rate optional. 
- No-increment training vs L_pair vs long-horizon target, same features.
- Proxy head quality/geometry vs DINO vs ridge; raw force bank vs Mantis; common-band vs native.
- Numeric chip/work vs none; raw root vs text proxy at same evidence; generated report + duplicate raw (deliberately misspecified diagnostic), lineage corrected vs generic covariance-only; genuine independent text if available. 
- Delayed origin refilter vs carry-forward vs artificial synchronization, at same actual information availability; no reusing stale as fresh.
- Bias scenarios/correlation vs independent with same roots; posterior stability on duplicate.
- First passage vs direct hazard vs A mixture under same censoring/landmarks.
- Physics-only graph vs allowed learned augmentation/graph GNN, synthetic true graph and null controls. No claims of causal direction from predictive improvement.
- Context absent vs known context and common-source ERM; strict zero-shot, few-shot separate, OOD flag. 
- End-to-end optional vs simpler staged. 
Primary factorial subsets if compute allows: joint rate × source provenance × delayed replay (2³), same heads and clock; compare custom effects and interactions. If limited predefine incremental + final leave-one-out. Intentionally disabled provenance baseline only diagnostic, not deployable.

### 13.3 Metrics and statistical plan
Primary confirmatory outcome choose one proper survival score (interval/censor NLL on identical time bins/support, or integrated Brier with valid censor adjustment) and one strong comparator before new cohort; point MAE secondary or co-primary with multiplicity plan, engineering G2 checks historical. For historical v8 use tool-macro MAE on registered uncensored power endpoint plus isotonic/interval sensitivities; report first-passage MAE separately from mixture (ours same predicted distribution); NLL of mass in matching time bin, not compare new interval NLL to old log-RUL grid NLL of differing units. NLL invariant only if consistent reference measure/bin; censoring-adjusted Brier/horizon score using training censor survival if appropriate, disclose informative censor caveat. CRPS for exact event (time unit clear) or appropriate censored score. C-index supplemental, repeated landmarks dependent, do not rely on frame-count CI.
Wear: raw annotation MAE/RMSE, within-tool residual SD, mean signed bias and between-tool abs bias, calibration, residual autocorrelation/lag, multi-horizon ΔW and rate proxy errors over long measured intervals. Instantaneous true rate not observed. RUL: median MAE for absolute-loss point optimum, historical mean MAE where A uses means with identical statistic, bias true life correlation descriptive, 50/80/90% interval coverage and width, lead/missed/false alarms, late third/last600s (true-life diagnostics only), skill vs elapsed, generalization ratio/gap, view MAE and J only if exact repo metric reproduced. Time-normalized cross-dataset only if shared targets. 
Group per independent tool/physical assembly, not events, folds, thresholds or seeds. Average seed predictions or scores within tool before paired inference. Per-tool effect list, group bootstrap CIs (n=10 unstable), paired sign/permutation under assumptions, bootstrap CIs sensitivity, no significance from nested validation duplicates. Report all seeds and fold failures. Power for prospective cohort use pilot paired per-tool standard deviation, predeclared smallest effect, delta and CI; e.g. approximate n=(1.96+.84)^2 σ_delta²/δ² for two-sided 80% power, only planning with plausible pilot variance; correlations within tool accounted. Ten tools not enough to prove 20 s improvement. No optional stopping based on partial folds. 
Coverage alone can be improved by wide intervals; report widths and proper scores. Failure probability calibration across thresholds/horizons, predictive distribution under shift. 

### 13.4 Go/no-go gates (provisional engineering criteria, not results)
G0 integrity: exact pinned split, raw labels hidden, source closure, timestamp units; fix historical review/environment issues before comparison. No future prefix effect, factor duplication invariant, no post-threshold label feature. If failure stop.
G1 numerical: Gamma mean/variance and CDF Monte Carlo agreement; zero-dose identity; nonnegative mass; sum normalization; threshold order; grid fine-convergence (<1% survival probability and <10s median on relevant source/synthetic queries), boundary/tail; delayed replay equivalence. If misspecification remains, reparameterize/simplify/PF validated, no run production. Synthetic checks above only partial G1 not full filter.
G2 process/measurement: compare measured-inspection HCDG to matched IT-003 on source OOF, source raw wear/forecast proper scores; not oracle guaranteed lower bound. Engineering aspirational within-tool SD≤10µm, annotation MAE≤14–15µm based on repository lab, increment calibration across tools (not independent proof of W). If not, prioritize geometry, new real measures, robust baseline; no strong RUL dominance claim. If a slower process model still predicts better with actual inputs, allow measured-inspection diagnostic disagreement, not hard fail from incomparable scopes.
G3 main historical development: matched all-fold v8 strongest A1rwW+M3 (do not hardcode 456 outside folds0–6), noninferiority margin 25s or predeclared meaningful improvement 10% relative, report as engineering screen; aim beats elapsed ≥6/10, first-passage improvement vs A under comparable definitions, near-end signed bias <+150s target, 90% coverage within ±5pp with width/score; target provisional. Need both proper score and error, not arbitrary 700s gate if different endpoint. If no gain negative result; retain simple model. No claims equivalence from non-significant difference.
G4 robustness: matched 88 view or documented new matrix, lower mean/worst degradation than A, no false increase in certainty from duplicated evidence, source-outage and feed-outage separate; every single-root view compare elapsed and coverage; original proposed 654s target applies only specific historical scope, not universal. 
G5 discovery: section 9 simulation recoverability, block stability, null controls, graph uncertainty, source validation predictive gain. If fails, G_phys stays hypothesis-specified, report exploratory. Better prediction never verifies causal edge intervention. 
G6 transfer: comparable wear definition and context support, source-only fixed parameters, target test locked; outperform ERM or report negative; calibration failures/unsupported target flagged. PHM descriptive. 
G7 confirmation: prospective independent tools with preregistered comparator and outcome; all independent measurements, interval/censor policy and label tolerances; estimated effect/CI and practical benefit. No guaranteed publishability. 

## 14. Problem anticipation register

| Risk before it happens | Detection | Remedy/fallback |
|---|---|---|
| Label power-law and model clock tautology | Raw forward score and isotonic/interval sensitivity vs historical power endpoint | Fit raw grades only, c=1 comparator, no c fixed based on exposed labels |
| Wrong physical edge chronology | metadata audit, abrupt jumps/resets/cross-tool duplicate | verified per-edge states/grouping; do not infer identity from filenames |
| First recorded label taken as W0 | positive first s, source intercept residuals | separate priors initial W and observations, measured calibration |
| Latent rate confounded with W and offsets | synthetic recoverability, prior sensitivity, repeat measures | constant offset shared nuisance, real anchors, simpler model |
| Process volatility confounded with measurement noise | posterior ridge/multimodality, synthetic scenarios | replicate annotations, κ grid/prior, source hierarchy |
| Vision and annotation share errors | independent metrology disagreement, overconfidence | blinded grade repeats, covariance/noise sensitivity; no claim true W measured |
| Low noise target unreachable | within-tool SD, long-window increment OOF | geometry, direct numeric chip/work, genuine additional inspection; avoid training huge head |
| Force sample rate mismatch | time/Hz/units checks | common bandwidth and fixed-time windows; native-only contextual path |
| Missing Fz / clipping | source quality flags, no variance, saturation | valid axis masks, no zero-imputation, robustness tests |
| Stale photos and reports counted repeatedly | prefix/root hashes, delayed replay test | factor at origin once, replace/replay, quality-age features not fresh evidence |
| Dependent logs double count | duplicate alias invariance | provenance closure, joint factor/proxy selection, not covariance alone |
| Hidden root inside cumulative text/reference | compare physically masked rebuilt logs | recompute feature view, invalidate descendants, preserve only accessible source |
| Poor calibration under shift | tool-level NLL, coverage+width, OOD | conservative flags, source-only recalibration, no target-peeking |
| Native grid rounds increments to zero | performed numerical diagnostic, exact mean/CDF test | moment-preserving kernel, fine-grid checks, full overflow, PF backup |
| Particle degeneracy static frailty | ESS/parameter support collapse | avoid PF initially; resample-move or validated conditional inference |
| Overparameterized latent graph | null simulation and precision/stability, equivalence | fixed graph primary, only small observed graph |
| Apparent causal edge due to common trend | detrending/raw sensitivity, placebo, lag controls | physically allowed edges, retain ambiguity, no effect claims |
| Censoring misclassified failure | endpoint final wear mismatch | event interval/right-censor, stopping-policy sensitivity |
| Gamma wrongly monotone under changed edge or abrupt failure | per-tool paths, measured damage records | reset verified physical edges; optional jump if labeled; restrict target |
| Acceleration incorrectly fixes optimism | late bias + calibration + source c compare | c=1 or dynamic candidate, better observations; no arbitrary penalty |
| Too few independent tools | bootstrap wide, repeated outer peek | exploratory reports; prospective tools, preregister/stopping plan |
| Domain contexts confounded | support table, leave-condition | conditional prediction not intervention, collect randomized repeated settings |
| Graph explanations misread as actual diagnosis | terminology and evidence trace | model-based explanation only, no true root cause claim |
| Tool-dependent train/test leakage | root IDs/splits and normalization audit | fit-only transforms, no full-life reference, group split |
| Excessive implementation complexity | profiling and gate tracker | simplest core passes first; no thermal/CRL fine-tuning until supported |

## 15. Repository implementation contract

Suggested working branch is `research/hcdg-fp` based on the pinned label revision. No overwrite of WP09, locked outputs, old labels, metric or RCA ledger. A1rwWF remains unchanged, reproduce via original configs; route wrappers read-only. Proposed package:
- `wp10_hcdg/contracts.py`: typed event, root, threshold, acquisition schema, timestamps, units.
- `wp10_hcdg/lineage.py`: transitive source dependencies, conflict/ownership, factor versions and removal/replacement, query ledger.
- `wp10_hcdg/features.py`: wp04 cache wrappers, source PCA, valid channels, common physical-time bank, ref states.
- `wp10_hcdg/heads.py`: ridge/MLP mean and positive scale, optional geometry, textual proxy, outputs factor contracts.
- `wp10_hcdg/calibration.py`: source-only OOF residuals, fit slope/quality scale/shrink correlations/bias priors, calibration artifact version.
- `wp10_hcdg/dynamics.py`: linear/transformed Gamma, source likelihood, hierarchy, optional z dynamics.
- `wp10_hcdg/numerics.py`: moment-preserving kernels, FFT mass conservation/overflow, Gamma CDF checks, particle fallback optional.
- `wp10_hcdg/filter.py`: state integration, interval and endpoint updates, posterior summaries, delayed origin checkpoint/replay.
- `wp10_hcdg/survival.py`: exact conditional CDF, absorbing transition, quantile/RMST, interval-censor likelihood.
- `wp10_hcdg/discovery.py`: physics candidate registry, observed graph, synthetic/controls, graph uncertainty, disabled primary.
- `wp10_hcdg/train.py`: source roles, stage configs, losses and refit.
- `wp10_hcdg/eval.py`: deterministic predictions lock, paired group metrics, robustness/transfer, source-only calibration.
- `configs/wp10_hcdg.json`: architecture configurations, fixed seeds, threshold and censor regime IDs, declared tolerances/weights, feature dimensions actual cache checks, choice rules. No hidden target metadata.
- `tests/test_hcdg_{schema,lineage,clock,transition,filter,release,survival,calibration,split}.py`, `rca_analysis/hcdg/` analysis scripts and prospective preregistration.
- `docs/hcdg/` architecture, methods, assumptions and audit, model card, exposure ledger references.
Input analysis mappings: wp01 lifecycle/acquisition/splits read, wp04 cached encoders, wp05 replay, wp09 reference/maintenance_log read, wp09 inspection and life_thirds comparators, installed existing metric code. Reuse as wrappers; no change to A's data, protected configs and existing invariants. 
Pseudo replay:
  for event in release_order:
      ledger.release(event)
      visible = compile_roots_and_quality(ledger, outage_view)
      revised = resolve_factors(visible, fixed_policy, calibrator)
      earliest = first_changed_origin(old_factors,revised)
      x = refilter(checkpoint_before(earliest), revised, clock)
      if query_due(event):
          forecast = survival(x, b, exposure_scenario)
          write_immutable(forecast, roots, hashes, query_id)
  # after predictions locked, eval joins labels; training uses only its allowed targets.
Unit tests: zero exposure, splitting clock no-info, analytic survival CDF, monotone thresholds, tail mass, no negative probability, low-step grid diffusion, numerical convergence, robust t likelihood vs known density, conditional joint vs sequential replacement, duplicate root no effect, report partial overlap, raw feed vs source dropout, delay-origin equivalence, permutations at equal origin, future prefix unchanged, calibration isolated by fold, labels not in runtime, no ID embeddings, measured-inspection scoring before assimilation, censor likelihood analytic test, native frequency physical time conversion, invalid channels masked, deterministic seeded simulation. 
Test prior to training, record all errors; benchmark max/median runtime per query and memory, process cache; fail-hard on integrity. Do not promise current computational performance until benchmark. 

## 16. Novelty, paper plan and limits

Candidate title: *Provenance-Aware Causal Degradation Graphs for Asynchronous Multimodal Tool-Life Prognostics*. Main novelty candidate is not gamma process, causal graph, asynchronous replay, Bayesian wear, multimodal encoders or RUL by themselves. The narrower publishable mechanism: a **provenance-aware origin/availability factor graph for joint wear-rate posterior and coherent threshold-crossing survival, with replacement of dependent proxies and robust/censored conditional transfer protocols**. Theoretical contribution could formalize:
1. alias invariance: adding a deterministic representation of already-owned roots leaves event posterior unchanged under fixed ownership;
2. origin-refilter equivalence: current posterior equals chronological inference over the same released evidence and factorization (under exact inference; numerical approximation error quantified);
3. analytic first passage for transformed Gamma with static frailty and mixture posterior; existing result family, not claim original Gamma first-passage theorem;
4. controlled evaluation of rate inference, provenance, true feed vs source outage, and survival calibration under held-out tools and acquisitions.
Prove 1 as factor set unchanged; prove 2 by equivalence of fixed released factor set and exact chronological filtering for permitted local/interval factors and retained joint likelihood; approximation/grid and multitime summary factors may break exact equivalence, test. These are engineering/methodological properties, not proof of actual machining causal effects. 
Recent competing papers already use causal graph spatial-temporal RUL [L31], causal meta graphs [L32], multi-edge hierarchical domain-adaptive experts [L33], and uncertainty-updated physics-guided GP tool monitoring [L34]; hierarchical noisy gamma processes [L5] directly overlap with our degradation model. Need benchmark with similar info and establish incremental evidence. Literature narrative review cannot certify no identical work. If provenance adds no value under realistic outages, rate model fails, or transfer negative, narrow claim to transparent evaluation or negative result; do not invent complexity. 
Manuscript: (I) empirical failure/rate bottleneck; (II) physical/source/inference graphs and assumptions; (III) measured-proxy calibration and asynchronous inference; (IV) first passage, censoring and proof/tests; (V) data/endpoint/power audit; (VI) strong matched baselines and source/latency/transfer ablations; (VII) uncertainty and prospective evaluation; (VIII) limitations. Candidate venues Reliability Engineering & System Safety, Mechanical Systems and Signal Processing, Wear, Journal of Manufacturing Systems, Computers & Industrial Engineering, EAAI, IEEE TII depending on strength. 
A convincing paper needs fresh independent tools and real independent notes or transparent derived-text proxy claim, clear sensor/label definition, stronger raw metrology and repeated conditions. Prioritize acquiring fresh tooling across conditions with calibrated physical observations and blinded labels over another massive neural model. 

<a id="references"></a>

## 17. Literature evidence map and references
Targeted narrative review, not exhaustive systematic search. Literature used for specific design decisions, not as evidence that HCDG outperforms baselines. Source papers consulted through available descriptions and selected full text; read complete methods and run reproducible comparators before manuscript claim. Direct source links below. The prior 22-reference review is incorporated and augmented with time-transformed/noisy gamma, static parameter inference, time-series discovery and 2026 competitors. 
- [L1] Nonastreda multimodal dataset, Data in Brief (2025): https://www.sciencedirect.com/science/article/pii/S2352340925006298 — physical observations vs derived spectral views, ten tools.
- [L2] MATWI official dataset: https://iiw.kuleuven.be/onderzoek/eavise/MATWI/MATWI — 17 tools, 1663 measurements; audit endpoints.
- [L3] van Noortwijk, 2009, survey of application of gamma processes in maintenance: https://doi.org/10.1016/j.ress.2007.03.019 — monotone stochastic process, inspection reliability.
- [L4] Lawless & Crowder, 2004, Covariates and random effects in a gamma process model: https://pubmed.ncbi.nlm.nih.gov/15456104/ — random effects and crossing forecasts already known.
- [L5] Leadbetter, Gonzalez Caceres & Phatak, noisy hierarchical Gamma processes (2024 preprint, 2025 journal): https://arxiv.org/abs/2406.11216 ; https://doi.org/10.1002/asmb.70014 — process vs measurement error identifiability and multi-unit partial pooling; central caution, not novelty alone.
- [L6] A non-degenerate Rao-Blackwellised PF for static parameters (2012): https://doi.org/10.3182/20120711-3-BE-2027.00184 — particle static degeneration; prefer deterministic core, validated alternative.
- [L7] Rubanova et al., Latent ODE (NeurIPS 2019): https://arxiv.org/abs/1907.03907 — irregular time continuous dynamics; compare baseline.
- [L8] De Brouwer et al., GRU-ODE-Bayes (NeurIPS 2019): https://arxiv.org/abs/1905.12374 — sporadic observation update.
- [L9] Aravkin et al., robust and trend-following Student-t smoothers: https://arxiv.org/abs/1001.3907 — heavy-tail residuals, distinguish online filter from noncausal smoother.
- [L10] Che et al., GRU-D (2018): https://doi.org/10.1038/s41598-018-24271-9 — informative missingness and elapsed time, policy confounding.
- [L11] Liang et al., MultiBench (2021): https://arxiv.org/abs/2107.07502 — severity and multimodal robustness evaluation.
- [L12] Yao et al., Multi-View Causal Representation Learning with Partial Observability (ICLR 2024): https://arxiv.org/abs/2311.04056 — identification of common info under assumptions; derived reports violate independent-view intuition.
- [L13] Xu et al., A Sparsity Principle for Partially Observable Causal Representation Learning (ICML 2024): https://proceedings.mlr.press/v235/xu24ac.html — assumptions, not generic sparsity causality.
- [L14] Yao, Chen & Zhang, TDRL (NeurIPS 2022): https://arxiv.org/abs/2210.13647 — nonstationary temporal latent identifiability conditional assumptions; simulation only.
- [L15] Yao et al., LEAP: https://arxiv.org/abs/2110.05428 — temporally causal process identification under conditions, not established here.
- [L16] Beyond DAGs: A Latent Partial Causal Model for Multimodal Learning (ICLR 2026): https://proceedings.iclr.cc/paper_files/paper/2026/hash/fc30fee1f5b307884f0d24f98a15088d-Abstract-Conference.html — latent partial structure ideas, not justified to add with few tools.
- [L17] Runge, PCMCI+ (UAI 2020): https://proceedings.mlr.press/v124/runge20a.html — lagged/contemporaneous discovery under assumptions.
- [L18] Günther, Ninad, Runge, J-PCMCI+ (UAI 2023): https://proceedings.mlr.press/v216/gunther23a.html — multiple contexts, latent context constraints.
- [L19] Gerhardus & Runge, LPCMCI (NeurIPS 2020): https://arxiv.org/abs/2007.01884 — latent confounders with assumptions.
- [L20] Peters, Bühlmann, Meinshausen, invariant prediction (2016): https://doi.org/10.1111/rssb.12167 — invariance under varying environments, not automatically true for tools.
- [L21] Pamfil et al., DYNOTEARS (AISTATS 2020): https://proceedings.mlr.press/v108/pamfil20a.html — explicit temporal structural learning/acyclicity.
- [L22] Gong et al., Rhino: https://arxiv.org/abs/2210.14706 — nonlinear temporal relationships/history-dependent noise, optional.
- [L23] Gensheimer & Narasimhan, Nnet-survival (2019): https://arxiv.org/abs/1805.00917 — censor-aware discrete hazard baseline.
- [L24] Image segmentation and depth-of-cut line (EAAI 2024, 108570): https://doi.org/10.1016/j.engappai.2024.108570 — actual wear measurement branch subject to scale.
- [L25] AKAZE tool wear volume method (Wear 2025, 205739): https://www.sciencedirect.com/science/article/pii/S0043164825000080 — registration, geometry.
- [L26] Pearl & Bareinboim, transportability (2014): https://doi.org/10.1214/14-STS486 — mechanism shifts, identification.
- [L27] Gulrajani & Lopez-Paz, DomainBed (ICLR 2021): https://arxiv.org/abs/2007.01434 — tuned ERM and model-selection discipline.
- [L28] Lee, Barber & Willett, hierarchical conformal inference: https://arxiv.org/abs/2306.06342 — exchangeable groups, not frame-level calibration.
- [L29] Ovadia et al., Can You Trust Your Model's Uncertainty? (NeurIPS 2019): https://arxiv.org/abs/1906.02530 — shift calibration benchmarking.
- [L30] Accelerated degradation data analysis based on Gamma process with random effects (2025): https://doi.org/10.1002/qre.3730 — existing random-effect accelerated stochastic model; avoid novelty claims.
- [L31] Zheng et al., Causal graph-based spatial–temporal attention network for RUL (CIE 2025, 110892): https://doi.org/10.1016/j.cie.2025.110892 — existing causal graph RUL, compare claims.
- [L32] Adaptive dynamic causal meta graph-task network for RUL (IEEE TII, 2025): https://digital.library.adelaide.edu.au/items/dc914134-f073-4bcc-bcd1-fac954151930 — graph RUL generalization.
- [L33] MTHDA-MEA cross-domain tool wear/RUL (CIE 2026, 112114): https://doi.org/10.1016/j.cie.2026.112114 — direct machining competitor, multi-edge hierarchy.
- [L34] Physics-guided Gaussian process with uncertainty-driven online updates for accurate tool wear monitoring (Wear 2026, 206992): https://doi.org/10.1016/j.wear.2026.206992 — direct online physics/uncertainty monitoring competitor.
- [L35] Data driven tool wear and remaining useful tool life estimation (Wear 2026, 206808): https://doi.org/10.1016/j.wear.2026.206808 — external experiment validation motivation.

## 18. Formal claims ledger and final constraints

| Claim | Status |
|---|---|
| Repo rate bottleneck and baseline results | Checked-in historical evidence, not causal proof |
| Raw wear diagnostic and numerical equation checks in 1.3 | Reproduced during design verification from repository annotations and synthetic draws |
| Exact conditional Gamma survival formula | Derived; numerical check passed for tested parameters, not all future dynamics |
| Alias invariance and refilter consistency | Designed structural properties; full system not implemented/tested |
| Better observation accuracy, calibration, RUL | Hypotheses, not obtained |
| Causal physical load effects, discovery edges | Exploratory, not identified |
| Cross-domain causal transport | Conditional mechanism hypothesis, no validated treatment-effect transfer |
| Independent language value | Unverified with current generated text; independent notes needed |
| State-of-art or paper acceptance | Not established; literature targeted, need matched prospective results |
| Initial hyperparameters/metrics, gates, timing | Proposed engineering decisions, revise only in allowed source-development scope |

Final instruction for implementation: do not expand beyond gated core until data integrity, numerical checks, source observation quality and joint rate posterior evidence are established. Preserve all baselines and report failures. The upstream repository remains unchanged. The previously supplied standalone verification companion reproduces the section 1.3 calculations; it is not production HCDG code. The earlier assessment’s promising time-transform, numeric photo stats, hierarchy, optional structure learning and proof tests are incorporated; unsupported causal-intervention and multi-latent claims explicitly removed from primary results. User decisions still needed before implementation: approved new branch, raw dataset access, availability of calibration/replicate inspection annotations and truly independent operator logs, exact target-domain cohorts already exposed, target operational risk/lead-time policy. 

## Appendix • Reproduce the acquisition audit

Save this excerpt as audit.py and run python audit.py PATH_TO_WEAR_JSON on the pinned file linked in R4. Output columns give lag, pair count, matching B count, negative count, median gap in seconds and median signed change in micrometres.

```python
import json, re, sys, statistics as st
from pathlib import Path
tools=json.loads(Path(sys.argv[1]).read_text())['trajectories']
def block(row):
    return re.search(r'B(\d+)/end$',row['event_id']).group(1)
for lag in range(1,10):
    pairs=[(a,b) for rows in tools.values() for a,b in zip(rows,rows[lag:])]
    changes=[b['wear_um']-a['wear_um'] for a,b in pairs]
    gaps=[b['tau_s']-a['tau_s'] for a,b in pairs]
    assert min(gaps)>0
    print(lag,len(pairs),sum(block(a)==block(b) for a,b in pairs),
          sum(x<0 for x in changes),round(st.median(gaps),3),
          round(st.median(changes),3))
```

<a id="build"></a>

# Part III • From checkout to a reproducible experiment

## 19. Establish the baseline environment

Use a separate checkout for the historical comparison. Preserve any local work on the current branch. These shell commands assume Git, Python with venv and access to the repository. The minimal environment runs the two audit listings only. For WP09 use its own pinned environment and record the hardware and package lock alongside its predictions.

```bash
git clone https://github.com/taanakoum/HMM-model.git project14-reproduction
cd project14-reproduction
git switch --detach af87d7f4a4918c4976f34bdefe3d2b385c775f8f
git rev-parse HEAD
python -m venv ../audit-env
source ../audit-env/bin/activate
python -m pip install numpy scipy
python -m pip freeze > ../audit-environment.txt
WEAR=labelsets/nonastreda-wear-v1/wear.json
test -s "$WEAR" && git hash-object "$WEAR"
# Save the two Python listings in the parent directory first.
python ../audit.py "$WEAR"
python ../Project14_HCDG_FP_Verification.py --wear-json "$WEAR"
git switch -c research/hcdg-fp
```

Record the Git blob ID and compare it with the object at the pinned commit. A pointer to an external artifact is insufficient. Verify JSON structure, units, row counts and tool identities. The earlier audit found 189 decreases among 502 adjacent pairs versus one among 472 lag-four pairs. If these disagree, inspect the revision, ordering, trajectory truncation and choice of raw versus transformed labels before changing any model. Matching counts alone cannot resolve what B denotes. Preserve the unresolved acquisition branch until documentation or a direct measurement can distinguish the alternatives in I.1.

## 20. Build and test in dependency order

The following filenames for run outputs are suggested conventions. The package in section 15 is proposed work. Each step should be a separate reviewable change. Keep the tests from every preceding step in continuous integration.

| Step | Implement and persist | Test before proceeding |
|---|---|---|
| 1 | Freeze source versions, extraction settings, unit conversions and rights to use the assets in manifest.json. | Every referenced file resolves and has a content digest. Report unavailable inputs explicitly. |
| 2 | Generate events.parquet and parents.parquet with stable IDs. Keep target outcomes in a separate store. | Detect cycles, orphan parents, impossible time ranges and duplicate IDs. Reject unknown time units. |
| 3 | Emit folds.json and one frozen list of forecast queries per protocol. | No physical tool crosses a prohibited boundary. Derived assets follow their root tool. A later outcome cannot change the inputs at an earlier query. |
| 4 | Run the reference model unchanged. Save original predictions and a separate mapping to comparable queries. | Check target, horizon, exposure unit, censoring and information access before computing any paired difference. List excluded rows by reason. |
| 5 | Implement the process prior and survival functions in float64. Run section 23. | Compare analytic conditional probabilities against simulation. Test zero exposure, crossed states, small shapes and tail mass. |
| 6 | Fit the exposure-only model and the permitted inspection baseline. Save prior parameters and per-tool diagnostics. | A fully masked sensor run reproduces its matched information baseline. No held-out tool receives a fitted identity embedding. |
| 7 | Train one observation head at a time. Persist predictions for unseen source groups and their calibration rows. | Trace each residual to a model whose fitting and preprocessing excluded the predicted group. Inspect errors by acquisition phase. |
| 8 | Connect the lineage compiler and filter. Save factor IDs, versions, state checksums and replay boundaries. | Pass the fixtures in section 21. Compare a fresh full-prefix computation with incremental replay. |
| 9 | Add eligible multimodal combinations, dropout training and optional neural variants in the registered order. | Reuse queries and corruption draws across competitors. Check both clean performance and degradation. |
| 10 | Freeze selection and export predictions before joining test outcomes. | A second evaluation process reconstructs every reported number from the locked predictions, masks, outcomes and metric configuration. |

### Minimal record design

Use separate fields for physical time and availability. A pass ID can identify a join without serving as a clock. For each event retain dataset, tool, run, event ID, modality, acquisition start and end, availability, exposure at origin, acquisition block, units, quality fields, root IDs, parent IDs, version and payload digest. For each forecast retain query ID, cutoff, accumulated exposure, threshold definition, information regime, planned future exposure, fold and model digest. Store one survival row per query and horizon with survival probability, posterior crossed mass, numerical tail bound and status. Store actual future outcomes in the evaluator only.

A cache key must include the split, upstream artifact digest, preprocessing version and information cutoff wherever the transform depends on history. Caching a full-run normalized feature and slicing it later leaks future information even if the filtering code is correct.

## 21. Integration fixtures with expected behavior

Use a synthetic tool and monotonically increasing exposure. The following times are wall-clock seconds on one synchronized clock. In this example a generated report is allowed as a fallback whenever its parent image representation is unavailable and policy permits the report.

| Record | Physical origin | Available | Root |
|---|---:|---:|---|
| Vibration window | 8–10 | 11 | V1 |
| Image capture, encoded later | 10 | 18 | I1 |
| Generated report from the same capture | 10 | 14 | I1 |
| Second vibration window | 19–20 | 21 | V2 |

1. At cutoff 10, neither V1 nor I1 is usable. At cutoff 12, V1 is usable. An unavailable payload must never be decoded to calculate quality.
2. At 15, accept V1 and the eligible fallback report. At 18, if the image has priority, replace the report. Restore the checkpoint before the affected update at origin 10 and replay all retained evidence in deterministic order.
3. At 22, compare the result against a fresh run with V1, image I1 and V2. A second delivery of the same image must leave the result unchanged. Retain the original published prediction at 15.
4. Simulate camera acquisition failure by removing I1 and all descendants. Separately simulate image encoder failure while preserving a report produced by an independent processing path. Those two interventions have different eligible evidence sets.
5. Perturb every later measurement, report and terminal label. Earlier forecasts must remain identical with fixed randomness. Also check that changing one tool cannot change another tool’s prediction through shared online normalization.

For a replay discrepancy compare the first divergent event, its active roots, transition interval and log normalizer. If they match, check checkpoint completeness, floating-point reduction order and random state. Persist sufficient history for the promised delay window. Route older corrections to an explicit offline rebuild or mark them unusable under a declared latency policy.

## 22. Training and evaluation orchestration

This pseudocode specifies data access boundaries. Implement the functions using sections 4–13. Respect the separate development and external protocols even when they share an adapter.

```text
for each preregistered outer split:
    isolate evaluation outcomes
    for each eligible candidate:
        for each inner split of the outer training tools:
            fit transforms and dynamics on inner training tools
            generate cross-fitted proxy residuals within inner training
            fit calibration from those residuals
            refit heads on inner training and replay inner validation histories
            aggregate validation scores by physical tool
    apply the frozen selection rule using only inner results
    repeat cross-fitting and calibration on outer training tools
    refit selected components on outer training under the same policy
    for each held-out tool and each registered intervention:
        start from the allowed population prior
        replay observations as they become available
        write predictions and diagnostics before accessing evaluation labels
    seal predictions and run the independent scorer
```

If too few independent groups remain for an inner calibration stage, apply the predeclared simpler fallback or mark the candidate infeasible. Never manufacture independent groups from overlapping windows. A calibration model learned from smaller cross-fit training sets may overstate error after refitting. Compare residual scale across training-set sizes within development and report sensitivity.

**Debugging order.** First compare evidence availability and outcome definitions. Then compare the prior, individual likelihoods, normalized state and survival calculation. Inspect optimizer behavior only after these agree. For divergent losses log the first nonfinite factor, its units, scale and support. For apparently excellent transfer check copied labels, shared tools, target normalization, future-derived report text and accidental use of the final run duration. For worsening calibration under dropout inspect residual dependence and whether stale observations are counted repeatedly.

**Release package.** Include a manifest, environment lock, configuration and fold hashes, per-tool scores, corruption seeds, excluded-query ledger, calibration plots, numerical convergence table, runtime and memory measurements, and a claim-by-claim comparison with section 18. Retain failed ablations. If the combined method loses to the simple baseline, report where and by how much. A negative result can still establish a measurement or benchmarking problem.

<a id="verification"></a>

## 23. Verification code and reference outputs

Save the listing as Project14_HCDG_FP_Verification.py. The first block checks the pinned label schema. The later blocks are self-contained mathematical examples and can run separately with the imports. The synthetic portion was executed for this edition. The real-data audit was not repeated for this edition.

| Synthetic check | Result | Interpretation |
|---|---|---|
| Conditional survival | 0.467204 analytic, 0.468287 simulated | About 1.19 Monte Carlo standard errors apart |
| Two increments with shared scale | 0.467543 simulated survival | Consistent with the single combined increment |
| Grid spacing 5, nearest rounding | Mean 18.0681 against 30 | Roughly 40% downward drift |
| Grid spacing 5, linear projection | Mean 30, CDF 0.522181 against 0.534346 | Correct mean can conceal a probability error |
| Grid spacing 0.5, linear projection | CDF 0.533453 | Refine again on actual parameter ranges |
| Duplicated Gaussian evidence | Posterior SD 8.9443 falls to 6.6667 | Reusing one observation creates spurious precision |

The script asserts the two simulation checks. Inspect the printed grid and duplicate-evidence diagnostics separately. The finite demonstration caps the grid. Production inference must account for overflow as specified in section 7. These examples do not test the fitted observation model or establish generalization.

```python
"""Read-only numerical verification for the HCDG-FP design.
Usage: python Project14_HCDG_FP_Verification.py --wear-json PATH/TO/wear.json
Requires numpy, scipy. No model is trained; synthetic checks are not real performance.
Pinned source: af87d7f4a4918c4976f34bdefe3d2b385c775f8f.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import gammainc
from scipy.signal import fftconvolve

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--wear-json",type=Path,required=True,help="Checked-in wear.json from the pinned label branch")
args=parser.parse_args()
d=json.loads(args.wear_json.read_text())["trajectories"]
assert len(d)==10 and sum(map(len,d.values()))==512
neg=0; total=0; delta=[]; times=[]; starts=[]; allwear=[]
for tid,rows in sorted(d.items()):
    ts=np.array([r['tau_s'] for r in rows]); ys=np.array([r['wear_um'] for r in rows])
    assert np.all(np.diff(ts)>0)
    neg+=np.sum(np.diff(ys)<0); total+=len(ys)-1
    delta.extend(np.diff(ys)); times.extend(np.diff(ts)); starts.append(ys[0]); allwear.extend(ys)
print('LABEL_AUDIT',len(d),sum(map(len,d.values())),int(neg),total,round(neg/total,4),
      'median gap',round(np.median(times),2),'first raw range',min(starts),max(starts),
      'raw range',min(allwear),max(allwear),'raw diff abs median',round(np.median(np.abs(delta)),2))
# Hypothetical (units exposure ks, wear um), not fitted to labels
rng=np.random.default_rng(20261219)
s0=1.0; h=1.2; c=1.5; r=14.0; kappa=.2; w=40.; b=70.
Lam=lambda s: s**c
a=(Lam(s0+h)-Lam(s0))/kappa; scale=kappa*r
analytic=gammainc(a,(b-w)/scale)
n=300_000
sample=rng.gamma(a,scale,n)
emp=float(np.mean(w+sample<b)); se=np.sqrt(analytic*(1-analytic)/n)
print('SURVIVAL',a,scale,analytic,emp,se,abs(emp-analytic)/se)
assert abs(emp-analytic)<4*se
# semigroup: distribution of sum with common scale
a1=(Lam(s0+.4)-Lam(s0))/kappa;a2=a-a1
x=rng.gamma(a1,scale,n)+rng.gamma(a2,scale,n)
print('SEMIGROUP',float(np.mean(x<b-w)),float(np.mean(x)),a*scale)
assert abs(np.mean(x<b-w)-analytic)<4*se
# No new run; demonstrate quantization drift in an intentionally sparse grid model.
# Homogeneous, a=.5 per step, scale=2, mean per step=1; 30 steps.
# Kernels discretize increments. Interpolate between adjacent nodes conditional on x;
# this is a numerically conservative projection, not exact distribution after each step.
step_shape=.5; step_scale=2.; steps=30; upper=170.
exact_mean=steps*step_shape*step_scale
exact_cdf=gammainc(steps*step_shape,30/step_scale)
for spacing in (5.,2.5,1.,.5):
    grid=np.arange(0,upper+spacing,spacing)
    edges=np.maximum(0,(np.arange(len(grid)+1)-.5)*spacing)
    kr=np.diff(gammainc(step_shape,edges/step_scale)); kr[-1]+=1-kr.sum()
    # linear projection of each continuous increment x onto adjacent nodes.
    l=grid[:-1]; u=grid[1:]
    p=gammainc(step_shape,u/step_scale)-gammainc(step_shape,l/step_scale)
    m=step_shape*step_scale*(gammainc(step_shape+1,u/step_scale)-gammainc(step_shape+1,l/step_scale))
    up=(m-l*p)/spacing
    kl=np.zeros(len(grid)); kl[:-1]+=p-up; kl[1:]+=up; kl[-1]+=1-kl.sum()
    for name,k in [('round',kr),('linear',kl)]:
        prob=np.zeros(len(grid));prob[0]=1
        for i in range(steps):
            z=fftconvolve(prob,k); prob=z[:len(grid)].copy();prob[-1]+=z[len(grid):].sum()
            prob=np.maximum(prob,0);prob/=prob.sum()
        # mid-cell split for <= threshold in approximate distribution
        cdf=prob[grid<30].sum()+.5*prob[np.isclose(grid,30)].sum()
        print('GRID',spacing,name, round(np.dot(grid,prob),4),round(cdf,6), 'exact mean',exact_mean,'exact CDF',round(exact_cdf,6))
        assert abs(prob.sum()-1)<1e-12
    if spacing==.5:
        assert abs(np.dot(grid,prob)-exact_mean)<1e-6
        assert abs(cdf-exact_cdf)<.005
# Double count demonstration conjugate equal Gaussian measurement: prior W ~ N(50,20^2), y=70±10
var=1/(1/400+1/100); mean=var*(50/400+70/100)
var_dup=1/(1/400+2/100);mean_dup=var_dup*(50/400+2*70/100)
print('DUPLICATE',mean,np.sqrt(var),mean_dup,np.sqrt(var_dup))

print("PASS: numerical checks completed; this does not certify the full proposed architecture.")
```
