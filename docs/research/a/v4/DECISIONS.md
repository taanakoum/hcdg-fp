# V4 decisions

Where the specification leaves a choice, contradicts itself or cannot be met as written. Fixed before any V4 forecast of a real tool was scored. Section numbers are those of
`Project14_A_V4_Neural_Generative_Degradation_Dynamics.md`.

## Model

| | Choice | Reason |
|---|---|---|
| D1 (II.1) | Readings that are released together form one group with one likelihood factor. A group belongs to its position in the order of the releases | content that arrives together must not be counted as independent |
| D2 (II.5) | Errors that stay with a tool and a view for its whole life are integrated out with a Kalman step per particle; arm `no_lasting_error` without them | errors of consecutive readings of a tool correlate by 0.3 to 0.9 ([V3.1 protocol](../PROTOCOL.md), the lasting error wanders); counted as new every time they would make the filter too sure |
| D3 (II.5) | The proposal of the start looks at the first released reading only through what is visible at the cutoff; without one it is the prior | "Do not use the first unreleased reading for initialization" |
| D4 (II.5) | 90% learned proposal and 10% prior share one flag per particle and interval; the ratio uses the density of the joint mixture | the specification forbids to multiply marginal mixtures |
| D5 (II.3) | Left-point scheme, at most 0.05 ks per step, split at every reading and physical change | II.3 |
| D6 (II.4) | A4.2 lives on a declared mesh of 0.05 ks and is interpolated inside a cell. Its rate is a 32-node quadrature placed between the knots of the spline | plain Gaussian nodes step over the kinks of the spline; both are checked against 64 nodes |
| D7 (II.2) | V3.2 is V3.1 with `memory_kind: bridge` | one change against V3.1, in the code of V3.1 |
| D8 (II.4) | Jumps are part of the main arm on real tools, but their number and size there are a sensitivity analysis. Recovery of jumps is claimed only on made-up tools | "Estimate real jump parameters only where the measurement design supports that claim" |

The Ruche registry scales wear by the median across fit tools of their 90th percentile of positive measured wear. Both the measurements and the tool weights come from the current fit scope.

## Training

| | Choice | Reason |
|---|---|---|
| D9 (II.6) | An epoch is 8 updates, each with 4 tools and 8 landmarks per tool | tools and landmarks as in section 4.1 of the inherited instructions; the number of updates in an epoch is not given |
| D10 (II.6) | The few numbers with a unit (start wear, slopes, shifts, widths and lasting errors of the readings) learn at 3e-3, new networks at 1e-4 | II.6 gives 1e-4 for new neural blocks; these are not blocks. Adam moves a number by at most the sum of its rates: 0.048 in all 960 updates at 1e-4, that is 1 µm of a shift and a tenth of the way from the first change slope (1) to its prior mean (0.5). The calibration would stay what it was, and zero, local and shared calibration would be one arm. At 3e-3 the sum is 1.45 |
| D11 (II.6) | Every loss term is divided by its mean absolute size over eight fixed batches of training tools, measured before the stage begins | section 4.2 of the inherited instructions. The coefficients of II.6 then mean what they say, and no single batch sets the scale |
| D12 (II.6) | Two training tools choose the number of epochs in a round of its own, where they are left out of physical process, reader, scales and training. Then the arm is fitted on all eight for that number. No stage ends before its warm-up; where its start had the better score, the report says so | found by an external audit: before, the two tools were still inside the readers. An answer of no epochs would have removed a part of the model without a word |
| D13 (II.6) | The passage of the limit is bracketed by the wear readings alone: below while a reading is clearly below, above from the first one that stays clearly above (90% quantile of the reading error). Open brackets count as censored. V3.1's imputed passage is the arm `imputed_event` | a target made by the older model would teach V4 to agree with it |
| D14 (II.6) | Self-supervision has three parts, masked reading 1.0, retrieval 0.5, next event 0.5, as in V3.1 | II.6 "inherited masked, retrieval and next-event objectives" |
| D15 (II.6) | One data set gives no second domain, so the cross-domain loss is reported as not supported. A cross-tool episode takes its place in every fourth update, with first-order gradients, under its own name `cross_tool` | II.6, `L_transfer` |
| D33 (3.1, II.6) | What counts as the usual change at some wear and exposure is fitted without the tool whose residual change is the target | the specification asks for a cross-fitted baseline. With the tool inside, the target moved by 4 to 10 µm (root mean square, four splits), against a spread of 13 to 21 µm |
| D34 (II.6) | The proposal stage trains the proposal by cross-entropy and lets dynamics, memory and emission warm up on L_gen at the same time | "30 for proposal and latent warm-up" |
| D35 (II.6) | The variational bound uses as many paths as the filter has particles: 32 at first, 128 at the end of the joint stage | II.6 gives one schedule for the particles of the training |
| D16 (II.6) | Main estimator: variational. Particle training is the arm `particle_training`, and `baseline_posterior` is compared with that one, because only the proposal may differ | one change at a time |
| D17 (II.6) | Parts that no loss reaches in an arm are left out of its training and named in the audit | a dormant part must not look trained |
| D18 (II.6) | The fine-to-coarse operator is trained apart, after the process is final, against the same process with fine steps. The arm `long_step` has the term in joint training | II.6 asks for both |

## Comparison

| | Choice | Reason |
|---|---|---|
| D36 (II.7) | `no_rate_evidence` reads the wear level of every recording with its spread, and when and how it was delivered, nothing else: neither the likelihood nor the history gets a predicted change, its spread, the description of the recording or its quality (blur, saturation, clipping, missing samples), and no pretext asks for them | line 738 of the inherited plan: only the candidate has the residual progression channel and a learned history of it. The comparison therefore tells what recordings say beyond the present wear. Which part of that is the predicted change is asked by `shuffled_rate`, what the graph adds by `no_graph` |
| D19 (II.2) | Matched wear: the same draws for every arm, from `no_rate_evidence`, in strata of 0.5 µm and again of 0.25 µm. Empty strata: 2, 4, 8 times the particles, then the flag `no_overlap` | II.2; lost probability is never spread over the rest in silence |
| D20 (II.7) | Trajectory rivals are trained on made-up paths, then on paths imputed by the main arm on training tools, then through generated samples on the readings. Imputed by A4.1 and not at all are arms of their own | dependence on the imputer has to be visible |
| D21 (II.7) | Rivals answer up to 1.6 ks. They are compared on the path and on the event within 300, 600 and 1,200 s, never on the life | the specification restricts them to supported horizons |
| D22 (II.6) | 2,048 futures per forecast; the score of every second one is stored beside it. The life uses twice as many paths | II.6 asks for 1,024 and 2,048 |
| D23 (III.1) | The audit runs on the fitted arm of every split and seed, with the losses one by one, a removed part retrained, and a new process that reloads the model | III.1 |

## Work on the cluster

| | Choice | Reason |
|---|---|---|
| D24 (III.2) | One row per stage instead of one per arm; arms that agree up to a stage share it | less work, and a lost job costs one stage |
| D25 (III.2) | One row per processor side by side on one card, if the pilot finds that they fit: it takes the smallest number within 5% of the best throughput that leaves a tenth of the memory free | the kernels are small: starting one takes as long as running it, so processors set the pace and the card has room |
| D37 (III.2) | Several small kernels of the solver, the splines, the jump counts and the losses are one. Which activations a training step keeps and which it computes again (`P14_RECOMPUTE` 0, 1, 2) is a matter of memory and not a setting of the model | the same law, the same draws and the same gradients: compared with the code of `8fcc93c` in double precision for six arms and all stages, losses agree to 6e-15 and gradients to 1e-12 |
| D38 (III.2) | The jobs of wave 1 take rows of waves 2 to 4 into places that wave 1 leaves empty. Rows of wave 1 always go first, and the job ends with them | no card waits; the order of the lists was fixed before any score and is not changed by it |
| D26 (III.2) | All rows of one comparison run on one kind of card | rounding differs between cards |
| D27 (III.2) | Five waves. 1: the main question once per tool. 2: its other seeds, and the main arm on the pairs of the earlier models. 3: what II.7 and III.2 require besides, the costly end-to-end route last. 4: every comparison that II.2 to II.6 name, then the simulations of known truth. 5, optional: first seeds 43 and 101 of the arms of waves 3 and 4, then arms that the plan does not name and all further pairs | every wave can be read alone; real tools come before made-up ones; until 31 December the comparisons of wave 4 stood in the optional wave, which left part II of the plan half answered. The control V3.1 is asked its own question in waves 1 to 3 (with and without rate evidence, all feed masks, outages, delays, copied clocks, exchanged rate readings) and has five further arms in wave 4 |
| D28 (I.1) | A stage is stored under the digest of its settings, its inputs and the source files that made it | found by an external audit: old checkpoints were used after the code had changed |
| D29 (II.6) | Readings of a training tool come from a reader whose whole fit, calibration included, excludes its group. The description that the history network sees comes from one encoder for all tools, after self-supervision without labels | no target may enter its own predictor. Encoders that are pretrained apart have different coordinates; training and forecast would not mean the same by one column |
| D30 (II.5) | What a group of readings says of the lasting error of a source depends on a draw (component, tail). The parameters behind it also learn through the probability of that draw | without this term the gradient of the evidence is biased; checked against enumeration |
| D31 (II.4) | A4.2 is generated on its declared mesh up to the last time asked for; every other time is read off its lines | II.4: an increment is never drawn again because another output time was asked for |
| D32 (II.2) | Another guide (neural CDE, GRU-D) stands in for h+ in the proposal and nowhere else. It learns by the cross-entropy of the proposal and, in the joint stage, by the bound | II.2 names it a history encoder for the conditioning of the proposal; branches, emission and masked readings stay those of the main arm, so the arm changes one thing |

## Not met

| | What | Consequence |
|---|---|---|
| N1 (III.2) | device shift is simulated (`shift-10`); there is no second device | no claim about real devices |
| N2 (II.6) | cross-domain transfer | see D15 |
| N4 (III.2) | the arms of waves 3 and 4 run with seed 17, but for `a43_continuous`, which is one of the laws; seeds 43 and 101 of the others are the first rows of the optional wave 5 | a single change is judged over ten tools and one seed until wave 5 has run; the main arm, its laws and the matched control have three |
| N3 (II.1, II.4) | cutting speed, feed and depth of the ten tools are not published. One spindle speed is confirmed; estimated values are not used. The context network has nothing to read on Nonastreda but a constant | no claim about other cutting conditions, and none about the context network |

## Bounds that the plan does not name

A bound keeps a density or a rate finite. The audit counts, at the states that a fitted model believes in, how many outputs lie within one per cent of theirs, and the report lists every
share above 1% ([bounds.py](../../../../wp12_research/v4/bounds.py)).

| | Bound | Reason |
|---|---|---|
| B1 (II.1) | Splines act on [-5, 5] and are the identity outside | II.1 asks for identity tails; a standard normal draw lies outside once in 1.7 million |
| B2 (II.2) | Spread of the start z0 and of the individual effect between 1/7 and 7; shift of the individual effect within 5 spreads, its log spread within 2 | a start without a floor of its spread can close in on one tool |
| B3 (II.5) | Learned logits may move the log probability of a regime by at most 4 either way, before it is normalised; tilts of the wear increments: shape within e, scale within e^2, normal draws within 3 spreads | the proposal may lean but never exclude what the model holds possible; weights stay finite |
| B4 (II.5) | Passing error of a reading at least 0.2 units: 4 µm for the level, 2, 3 and 5 µm for the changes | the likelihood of a mixture has no maximum without a floor. 0.2 is the choice of [V3.1](../PROTOCOL.md), additions 9 and 14 |
| B5 (II.5) | Flow for the readings: log spread within 2; an earlier reading enters the condition of a later one within 8 units | the inverse stays finite. The density of a reading itself is never clipped |
| B6 (II.4) | Dispersion of the wear at least 0.05 µm, scale of a jump at least 1 µm, scale of the start at least 5 µm | a scale of a fit may not be zero |
| B7 (II.6) | Log spread of the predicted change of the progression branch from -3 to 2 | auxiliary task, no forecast reads it |
| B8 (II.7) | Log hazard of the rival `direct_survival` from -12 to 8 per ks | a rival, not our model |
| B9 (II.2, V3.2) | Drift of the bridge memory between -1 and 1 with a pull of one per ks towards zero, noise within 0.5 / sqrt(4); wear divided by 100 µm | an unbounded drift that feeds back on its own state diverges under Euler-Maruyama |
| B10 (II.2) | Field of the neural CDE passes a tanh and is divided by sqrt(34) | usual safeguard; the size of dH does not depend on the number of channels |
| B11 (II.3) | Bounds of drift, diffusion and memory of V4 | given by the plan; counted as well |
| B12 (II.6) | Every loss term is divided by at least 1e-4 | a term that is zero at the start may not blow up |
| B13 (II.6) | In a cross-tool episode each gradient of the calibration is cut to [-1, 1] before its two steps of 0.05 | two steps on two tools may not throw the calibration out of its range |
| B14 (II.3) | The long step moves state and memory by at most 3 per ks, its noise is scaled by 0.3 | it starts close to standing still, as the fine steps do |

The support adapter had a bound of its own, a scale between 0 and 2. The plan names none, and it is gone.
