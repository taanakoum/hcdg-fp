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

## After the audit against the plan, demand by demand (30 and 31 December 2026)

Four audits compared every demand of the plan with the code. Many parts were built smaller than demanded or were not connected, and the tests had not shown it. What was simply repaired is in the history; here is what had to be decided.

- **B5-043. Replaces B5-009.** A teacher that had seen the validation assets of a fold could label for that fold, against the plan ("all processes including selection exclude the held-out asset"). Fits were stopped, and the router of `v4` was chosen, on assets
  whose outcomes had reached the student through its labels. The outer test was not touched. Now the validation part of a fold is the partner of its test part (0-1, 2-3, ...), for every seed and arm, and the thirty populations leave out four of ten parts: two whole
  pairs (10), or one pair and two parts of other pairs (20). Every label still rests on exactly two populations that saw neither the test, the validation nor the labelled part, and the number of fits is the same. The price: teachers learn from six parts instead of seven.
- **B5-044.** Comparisons that the inherited plan names and V5 takes over are arms: no pretraining, source-specific pretraining, trained patches instead of Mantis and of DINOv2, hashed words instead of Qwen3, three text cases, controls that see only clocks, only metadata
  or no exposure, labels weighted for censoring, and a dense transformer of equal computation. Most run with one seed. "Independent note" is no arm: no data set here has one.
- **B5-045.** Weight decay follows the plan by the letter in V5: everything decays except biases and normalizations. V3 also leaves out embeddings and stays as it is.
- **B5-046.** B5-001 has a second reason, which weighs more: sixteen points per 60 s cannot integrate a hazard that reads waves with a period of 6 s (up to 1.7 % error in a cell). The plan asks for both; `v5-literal-clock` has the waves as written and eight parts per cell.
- **B5-047.** Arms without a graph (`v5-plain`, `v5-dense`, single tasks) have two decoder blocks, not three: the plan gives the blocks in between to the memory of the graph, and there is none. `v5-dense` makes up for it, since it has as many parameters as `v5`.
- **B5-048.** Lifetimes of XJTU-SY keep bins of 1800 s and risks at 1800 and 3600 s in the tables of V3. The plan asks for 60 s for the historical comparison, which is the cutting tools; these bearings run for hours. The hazard of V5 is continuous.
- **B5-049.** A forecast of V3 on MATWI and CWRU now names why it has no lifetime. Forecasts and losses are the same, but new seals of these two data sets have another digest; no V3 network had been trained on recordings of machines before.
  In NASA a recording is unusable as a whole when one of its channels leaves the range of the recorder (2 of 162). Judging each channel alone was tried and taken back: it freed one sound channel, which is far weaker than in every other recording and plainly broken too.
- **B5-050.** The strength of the local correction in the arm `field` is learned over episodes on the source data sets, as Amendment 1 says. Its features come from the fitted network, which has seen those assets, so the strength may come out too weak; the default strength is
  reported beside it. New fits for this alone were not worth their price.
- **B5-051.** Evidence comes from the recordings of the real tools on the cluster. On the laptop only module tests run. The first job on the cluster is a rehearsal: all test suites, then every arm and stage with tiny networks on real recordings and a real GPU; no later job
  starts without it. Campaigns in synthetic worlds stay registered and come last.
- **B5-052.** Fewer fits than registered at first, on the owner's request of 30 December: 4,490 in the main campaign instead of 6,180. Wave 0 (three seeds) answers V5-H1 and V5-H2. The controls of V5-H3 to V5-H7 have three seeds as well (waves 1 and 2).
  All other named comparisons have seed 17 only, although the plan speaks of three seeds; a report names the number of seeds beside each comparison, and two more seeds are one line in `arms.yaml`. No arm that the plan names was left out.
- **B5-053.** After a passed check on the cluster only `hardware.yaml` and `arms.yaml` may change, because the profile fills in the workers and the depth of `v5-dense-flops`. Every other change of the code needs a new check.

## After the second audit against the plan (31 December)

- **B5-054.** Whose recording a query belongs to is written into every row of a teacher's forecasts. Before, V3 and V5 cut the asset out of the query ID, which is right for four data sets and wrong for Nonastreda (`nonastreda/T1R2B1/end` belongs
  to `nonastreda/T1`): all of its gain labels were dropped without a word, for two of the five primary tasks. An asset with outcomes and without a label now stops the campaign, and a test forbids to read an asset out of an ID.
- **B5-055.** The transfer, setting, device and synthetic campaigns have three seeds of teachers like the main one; they had one, which no decision had said.
- **B5-056.** V5 reports false alarms per hour, missed events and the delay of a warning at the budget of the validation assets, as V3 does. No data set of recordings has an annotated onset, so for them the table holds the reason.
- **B5-057.** Replaces B5-001 and B5-046. The hazard of `v5` reads time as the plan writes it, at 1, 10, 100 and 1000 s. Sixteen points per 60 s cannot integrate waves with a period of 6 s, so the cells are halved until the integral has
  converged, which the plan asks for: with eight parts per cell the largest error of a cell is 6e-9 for new weights, 7e-8 for weights twice and 8e-5 for weights four times as large. A long life is computed in pieces that are computed again for the gradient. The scales of B5-001 stay as the
  comparison `v5-long-clock`; the arm `v5-literal-clock` is now `v5` itself. A sealed hazard has 24 parts per 60 s. No network had been trained with the old scales.
- **B5-058.** Replaces the last sentence of B5-036. The text encoder learns in the native arms as well: the plan names vision and text. In `v5-native-final` that is its last block and its last normalization, in the arms of low rank maps in all of
  its blocks, in pieces that are computed again for the gradient. `v5` itself keeps all three encoders frozen.

## After the audit of the formulas (31 December)

Every formula of the plan is computed a second time, from its wording, in `test_b_v5_formulas.py`, `test_b_v5_plan.py` and `../test_b_plan.py`. These are the places where the code does something else than the wording. None of them changes a target or a score.

- **B5-059.** A field of the metadata, the quality or the settings that never varies in training is divided by 1, not by 1e-6 as `max(IQR, 1e-6)` says. In training both give zero. On another machine the literal rule would turn a difference of 0.1 into 100,000. Also in V3.
- **B5-060.** Four numerical choices. (1) The loss of the next recording is the squared distance of two unit vectors, averaged over recordings and not over coordinates: the mean over 256 coordinates would make its weight of 0.5 a weight of 0.002, and another one for
  every width. Also in V3. (2) The router reads the estimated informativeness and the estimated variance between teachers as log(1 + x), the form in which the plan has them learned, and every one of the fourteen numbers is limited to +-10. (3) The 256
  common samples behind the divergence of wear are the 256 mid-quantiles of the revealed density and not random draws; the error of the integral is stored with the labels. (4) The diffusion control keeps a clean value within +-6 standard deviations
  while it samples, because the first steps divide by nearly zero.
- **B5-061.** The laws of onset are combined inside the intensity and not as chances of an interval: the weights of the experts multiply their rates, and the sum is integrated once. The plan allows this for weights that change with time, and only so do
  intervals of different length agree with each other.

The other direction, from the code to the plan: every number in the code that decides something was looked up in the plan and in this list. Two had no source and were wrong, the others are written down here.

- **B5-062.** The gain of an event by a drawn horizon is divided by its own reference loss with the least value of the plan, 0.0001. Until now the least value was a tenth of the largest reference of that lifetime, which made gains at early horizons too small and
  which nobody had written down; the fixed horizons followed the plan all along.
- **B5-063.** The domain code of a support asset is made from the mean of all its states, as the plan says, wherever a forecast is made or judged. Until now it was the mean of eight states spread over the asset. Inside an update it still is, because the states of
  up to eight assets are computed again with every step of the joint stage.
- **B5-064.** Numbers that the plan leaves open. The subset selector (B5-018 names the other comparators) learns the excess loss with a Huber loss on values limited to +-5 reference losses, and on the validation assets it takes the largest tolerance of a fixed grid
  that costs at most 0.01 reference losses on average. Stochastic evidence counts as collapsed below 0.01 nats per coordinate; this is only reported. Standard deviations of embeddings are at least 0.001 before a division.

- **B5-065.** The audit of a finished network disturbs its parts, and looks for leaks, on every data set of its campaign, the one with the most views first. A part has to matter on one of them; where it matters on none and should, that is an error. Until now it
  asked the first data set of the alphabet, CWRU, which has one source and no lifetime: pairs, bins and horizons could not matter there, and no view concealed anything. Where every query lies before the event by definition, the head of V3 for the mass at zero is
  unused and the audit gives that as the reason.
- **B5-066.** In an episode the audit counts the labels of the queries that are judged, and no longer those of the support. A loss that looks at no lifetime cannot teach its heads; the task loss, which is asked in the same audit, has to.
- **B5-067.** A step whose attempt was killed, or failed, begins again with a clean folder: results that are never replaced (weights, shards, labels, sealed forecasts, audits) move to `left/<time>` inside the folder of the step. Nobody has read them, because
  a step is read only after it has succeeded, and nothing is deleted. The state of the training stays, so a fit goes on from its last saved epoch. Until now a teacher that was killed between its weights and its forecasts could never be finished, and
  everything that needs it stood still.
- **B5-068.** The audit takes the gradients of every loss microbatch by microbatch and adds them up, as the training does. Until now it kept the graphs of all losses of an update until the end. With the long histories of XJTU-SY the audit of a tiny network took
  16 GB and died; on the cluster every audit would have needed several times the memory that is reserved for its fit. The gradients are the same.

## Use of the GPUs (1 January 2027)

No entry below changes a network, a loss or a number in a batch.

- **B5-069.** A farm fills its GPU by measured loads. The profile runs copies of one fit side by side for every stage that a campaign has many of, and for a small and a large network. From this each kind of fit gets a share of the card, which is one over the smallest
  number of copies within 3 % of the best throughput, and a promise of memory. Until now every fit counted as one of `workers` places, as measured for the joint stage alone, although 3,340 of the 8,055 rows are forecasts, which keep no gradients. A kind that was
  not measured borrows from its stage, then from the joint stage.
- **B5-070.** One farm can work on several campaigns (`--also`). The first has precedence in everything; the next gets what it leaves free. Each keeps its own list, claims, failures, seal and report.
- **B5-071.** Nodes whose GPU broke under earlier runs of Project 14 (`ruche-gpu13`, `ruche-gpu16`, both 8 December 2026) are excluded in every job file, with the reasons in `jobs/research/b/bad_nodes.txt`. On `ruche-gpu16` a GPU test had passed 20 minutes before
  all fits crashed. So a job asks its GPU for 20 seconds and over 70 % of its memory, and a farm leaves a GPU on which two fits lost the device within 30 minutes. A second failure, or a failed test of two minutes, writes the node into `$P14_STATE/bad_nodes`, and the farm
  submits itself once more for another node, once only. Failures on such a node count against no fit.
- **B5-072.** `device-side assert triggered` is an error of the program and not of the card: it comes from an index out of range in our own code. It is not tried again, and it makes no node suspicious.
- **B5-073.** Tokens, check and profile are one job (`start.sbatch`), because three jobs wait three times in the queue. The profile chooses between MPS and no MPS by itself; `choose_profile.py --write` fills in the two files that may change after a check.
