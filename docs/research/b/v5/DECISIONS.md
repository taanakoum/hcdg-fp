# Decisions of B V5 (append-only)

Numbers B5-001... belong to this version. Decisions of V3 and the evidence field are in `../DECISIONS.md`; the registration is `PLAN.md`. All of these were taken before any V5 network was trained on recordings.

## Network

- **B5-001.** The hazard network reads time through waves with scales of 10, 100, 1000 and 10,000 s, not 1 to 1000 s as written: remaining lives here are thousands of seconds, and a scale of 1 s would only add noise. The literal reading
  is the arm `v5-literal-clock`.
- **B5-002.** One evidence graph per task. Nodes are the latest 16 recordings of each source and one pooled node for the rest; `v5-exact-graph` keeps every recording. "Same device" means same kind of sensor, because all recordings of one
  asset come from one machine.
- **B5-003.** The utility network reads the graph through a residual map (`lift`) that starts at zero, so a graph that carries nothing changes nothing.
- **B5-004.** A lifetime has one set of expert weights per cutoff, from the average router input over twelve horizons (0, 60, 300, 600 s and eight quantiles of the training grid). Weights that change with the horizon could make a survival
  curve rise.
- **B5-005.** Every decoder is sealed in a form that the common scorer reads: chances for classes, a mixture of Student laws (or of spline flows) for wear, survival on a grid for lifetime: 12 parts of a 60 s bin for the hazard, 60 for the
  flow, 1 for the grid. All of them are scored on the same bins of 60 s, so a finer grid gives no advantage.
- **B5-006.** Several findings of one part form one outcome. A mixture of laws can know which findings come together; the score is the joint log score divided by the number of annotated findings. A finding that nobody judged is marked in the
  label and enters no loss.
- **B5-007.** Zero support: the domain code is the prior and the local correction is exactly zero. The part of the code that reaches the router starts at zero (`Domain.enter`).
- **B5-008.** `v5-dense` is the plain transformer with as many parameters as `v5` (17 blocks, 42.6 million against 43.1). With 12 blocks it had only 33.7 million; a test now compares the two numbers.

## Labels of utility and training

- **B5-009.** Teachers come from thirty overlapping populations that leave out three of ten parts, every pair of parts exactly twice. One set of teachers serves all ten folds: a fold uses the nine populations without its own part, and every
  training asset has two of them. Every teacher that labels an asset has never seen it, nor the assets of the test part.
- **B5-010.** Numbered replays (which recordings are lost or late) have one seed for all fits. Teachers and students of every seed must speak about the same replay.
- **B5-011.** Informativeness is a Kullback-Leibler divergence in nats. V3 divides it by the reference loss and keeps doing so.
- **B5-012.** A tie, which feeds the point mass of the `hurdle` law, is a forecast that is identical bit for bit, not one that is close.
- **B5-013.** Drawn horizons of a lifetime: the next look and eight uniform ones. The routers read the horizons of B5-004.
- **B5-014.** The gradient of a quantile loss has a floor of 0.02 at the borders, otherwise a wrong extreme law would never come back.
- **B5-015.** Episodes hold out a domain (a data set); a domain with fewer than two assets gives asset episodes instead.
- **B5-016.** The arms `v4` choose router strength and scale by validation loss from the registered grid, ties go to the weaker router, as in B-021.
- **B5-017.** `subset-loss` is an adaptation of the idea of COVA-MTL, not a reproduction: a small network on the finished plain network foretells the loss of every subset of sources from cheap previews. Losses are compared at the same sources
  that it chose (`access.csv`).
- **B5-018.** The generative comparators (diffusion, flow matching) fill in missing embeddings that only the experts read, 16 draws per forecast. What they draw never counts as an observation, a label or an explanation. Flow matching of lifetimes
  learns from complete lives only and is described as such.

## How much of the history may change

- **B5-019.** The joint step is run five times: with the whole history at its small rate (`v5`), with none of it, with its last block, and with maps of rank 8 and 16 in its attention. Maps are added to the weights when a fit ends, so a
  checkpoint always has the tensors of the plain network and everything after it is the same code.
- **B5-020.** The pretrained native encoders (Mantis, DINOv2, Qwen) are frozen in every arm, and their tokens are read from a cache. The requirement "final native block trainable" is **not implemented** for them: it would need the input of
  the last native block of every recording. It is open and stated as such in `requirements.csv`.
- **B5-021.** Single tasks: five arms repeat `v5-plain` with nothing but one primary task, on the same pretraining. Their control is `v5-plain`, which learns all tasks.

## Transfer

- **B5-022.** Zero support has two meanings that are kept apart. For a new condition or camera position the output exists, and the forecast is made as it is. For a new data set no compatible output exists, and the row says `unsupported`.
- **B5-023.** How long to adapt is found inside the support: with two or more assets, each half judges a fit on the other half, and the mean of the two best epochs is used for the fit on all of them. With one asset the cap is used.
- **B5-024.** The same losses decide, for every task, whether to borrow at all: the way `choice` takes `adapter` or `twin` (the same network trained on the support alone). Ties and unknown losses stay with the shared network. The evaluation
  assets never enter; their regret is reported.
- **B5-025.** While a support asset is used for training, its domain code comes from the other support assets. A forecast has no more than that either.
- **B5-026.** On a target the utility learns from the task loss, because there are no labels of gains there; the faithful gradient barrier holds for the source only.
- **B5-027.** `lora` in the transfer study has the rank that gives it as many new numbers as the parts that `adapter` trains, for a comparison at equal size.

## Scores

- **B5-028.** The gain laws of all arms (mixture, normal, flow, point mass) are compared by the probability of 20 cells between fixed gains, with a floor of one in a million. A density cannot be compared with a point mass.
- **B5-029.** The gain that a forecast itself expects (the divergence between its laws) is integrated for all twelve edges on one grid per query. Pairwise sums over the parts of the mixtures cost the square of their number: 18 s for one wear
  forecast of `v5`. The grid agrees with adaptive integration to 0.2 %, and becomes finer where a density does not integrate to one.
- **B5-030.** Two values whose difference is below one millionth of the largest value are a tie in every rank, and a smaller set of sources is "better" only by more than that. Before, equal forecasts of different arms had different ranks,
  and an arm whose views were all equal was said to be better off with fewer sources.
- **B5-031.** Scores are kept as one table of numbers per task instead of one text row per forecast. A campaign has 1.4 million forecasts.
- **B5-032.** A question that the data cannot answer (no complete life, no compatible output, a support without variation) is `BLOCKED` with its reason. It is not repeated, not counted as a failure, and the seal and the report name it.
- **B5-033.** GPU results are compared with a tolerance of 1e-4 when an audit repeats a forecast; sums in parallel are not the same to the last digit. On a CPU they are.

- **B5-035.** The explanations of V5 are a stage of the campaign (`explain`) for `v5`, `v5-free` and `v5-plain`, on every fold and seed. A record says how a forecast changes when a recording is taken out, a region says how it changes when a
  part of a recording is taken out, against 32 deletions of the same size at random places. All seeds explain the same queries, so that the report can say whether two seeds name the same source and the same region. The stage has no access
  to outcomes and does not enter the seal. Attention weights and the weights of the experts are never offered as an explanation.
- **B5-036.** `v5-native-final`, `v5-native-lora8` and `v5-native-lora16` let the pretrained signal and image encoders learn in the joint step: the last block at 1e-5, or maps of low rank in all blocks at 3e-5. Everything before that step is
  the same fit as for `v5`, so the frozen control is `v5` itself. Such a network reads the recordings, because the tokens in the cache come from the frozen encoder; it refuses tokens from the cache. A checkpoint holds only what was learned
  and names the encoder by its digest. The text encoder stays frozen in every arm: all clauses here are derived from the sensors, and one of its blocks has 15.7 million parameters, more than the eight blocks of the history together (14.2 million).
- **B5-037.** What a stopped fit leaves behind includes the averaged teacher of the pretext losses. Before, a joint fit that was cut by the end of a job went on with the teacher of its first epoch and ended with other weights than an uninterrupted one.
  On the CPU two equal fits in two threads differ in the sixth digit, so the test compares the difference with the way that the weights have gone.

## Names

- **B5-034.** `PLAN.md` calls the control of V5-H5 `v5-singles`. The arm is `v5-noeffects`; nothing else about it differs.

## After the first tiny campaigns on real recordings (28 December 2026)

- **B5-038.** What no part of a network reads is not built. The scale through which the router reads the domain code (32 numbers) exists only where a router learns weights, and the modulation of the graph (103,296 numbers) only where there is a graph. Before,
  `v4`, `v4-inform`, `v5-equal`, `v5-one-expert` and `v5-nograph` held numbers that no loss could move, and the gradient audit of `v4` stopped at them. These numbers were never read, so they changed no forecast. The start of `v5-nograph`
  is drawn anew after the missing part; nothing had been trained with the old one.
- **B5-039.** The clock of a data set enters a network as the history converts it: NASA counts minutes, the network reads seconds. Before, a network with NASA among its training assets was refused.
- **B5-040.** A held-out data set that shares no task with the training assets gets no labels of gains. Its forecasts are `BLOCKED` with the reason; the other stages go on.
- **B5-041.** The gradient audit excuses the weight of the operating conditions where no condition is known, and the horizon of the router where no lifetime is forecast. Both are checked against the batches that the loss really saw.
  CWRU has neither.
- **B5-042.** On a GPU the fixture runs in the precision of the campaign. A farm that shares a GPU names it by its UUID, because the sharing service numbers the GPUs of a job anew.
