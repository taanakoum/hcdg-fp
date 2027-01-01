# Step 21: B V5, distributions of gains and a mixture of forecasts

**Date:** 26 to 31 December 2026. **Base:** `step-19-b-evidence`. **Branch:** `step-21-b-v5`. No network was trained on real recordings and no GPU was used, so this note has no result about a machine.

**Hypothesis (V5-H1):** a network that has learned the distribution of the benefit of a new observation from teachers of other assets forecasts unseen assets better than the same network trained by the task losses only.
**Falsified if** the Holm-adjusted paired test over the five primary tasks does not exclude zero. **Not tested yet:** the campaign needs a GPU and the owner's approval.

## What was built

`wp13_evidence/v5`: a history encoder in continuous time, an evidence graph over single recordings, laws of the gain with their terms of pairs and triples, a domain code from a few labelled assets, four experts whose whole forecast
laws are mixed, a continuous hazard for lifetime, stochastic evidence, imputation by diffusion and by flow matching, and transfer to a new data set, setting or device in eleven ways. Around it: labels from teachers that never saw the
asset, a list of all fits, one farm per GPU, a cost estimate from measurements, scores, tables, explanations, gradient audits, job files, and a [runbook](../../research/b/v5/RUNBOOK-RUCHE.md) for the cluster. V3 is unchanged and is
the control. 78 arms are registered; each one changes one thing.

## What was checked

| Check | Result |
|---|---|
| A forecast without a recording equals a rerun in which it was never made | for all eight views, all histories and the stochastic arm, in double precision |
| Future recordings, labels and clauses change no earlier forecast | tested on every change |
| Every loss reaches the parts that it should and no other; no part is dormant | `v5` on real CWRU recordings with the real Mantis encoder: 4,810 checks, no problem, forecast repeated by a new process (`180890e`). Every other arm: in the rehearsal on the cluster |
| New scorer and tables against the old ones, on 12 sealed forecasts of a fixture | equal to 2e-6; ranks differ where values are tied, on purpose |
| Tiny campaigns from the first fit to the report | six arms in a clean clone of `78bdfd3`: 40 rows finished, 2 without an answer in the data. `v5` alone at `81f9d54`, after the audit: 24 of 24 rows, report written |
| Real recordings through tiny networks | at `180890e`. NASA to CWRU: every row finished, or was refused because the two share no task. CWRU with Mantis: 23 of 30 rows before the time limit, no failure. Both found errors at `78bdfd3`, see below |
| Tests | all suites passed in a clean clone of `78bdfd3`. Since then only module tests of what changed, because the laptop is shared; the complete suites are the first thing that the first job on the cluster runs |

## Found on the way

- **A fit that was cut by the end of a job went on with an old teacher** in the joint step and would have ended with other weights. Every campaign on Ruche would have met this. Fixed, with a test that failed before (B5-037).
- **Maps of low rank never reached DINOv2:** the installed library names its attention maps differently than the selection expected. Fixed for V3 and V5.
- **The comparison of two populations of teachers mixed two families of teachers**, which gave a domain effect where there was none. Fixed.
- **Ties decided ranks:** forecasts that are equal except for the last digits had different ranks. Now a difference below one millionth of the largest value is a tie (B5-030).

## Audit against the plan (30 and 31 December)

Four audits went through the plan demand by demand and looked for the code that does it, as the campaign on the cluster would run it. Of 237 demands (some were counted by two of them) 149 were met, 46 were built smaller than demanded, 35 were missing and 7 depart
with a decision. The tests had shown none of it. All are repaired in code; one waits for a number from the cluster (the depth of `v5-dense-flops`). The heaviest:

- **Teachers had seen the validation assets** of the folds that they labelled, so the choice of epochs and settings was not blind (B5-043).
- **The controls that see only clocks or only metadata** were closed in the history alone. Graph, experts, router and domain code still read the recordings.
- **Laws of the gain, the integral of the hazard and the weights of the experts ran in bf16**, which the plan forbids for them.
- **Bearing faults had left the main test**, and tables averaged over data sets.
- **Losses:** equal use of the experts was asked per asset instead of per update; one arm had no diversity term, another paid its divergence twice.
- Real recordings had already shown what synthetic ones hide: NASA counts minutes, CWRU publishes no settings, and NASA and CWRU share no task (B5-038 to B5-042).

### Second pass: line by line, and every formula (31 December)

The binding part of the plan has 397 lines that say something. `docs/research/b/v5/conformance.csv` gives each of them a demand and a proof: 411 rows, of which 355 are answered by 298 tests, 16 by documents, 6 by tables that only the cluster can fill, 5 by steps of the
first job and 11 by a decision; 18 lines ask for nothing. The expected values in these tests were typed from the plan and are compared with the networks that the registered campaign builds. Every formula was calculated a second time by hand, with SciPy or by automatic
differentiation. `plan_check.py` refuses a table with a hole, and the first job on the cluster refuses a commit if one of these tests has not passed there.

What this pass changed:

- **The hazard read time on its own scales**, not at 1 to 1000 s. It now follows the plan, with a finer integral (B5-057).
- **The text encoder could not learn** in the native arms (B5-058).
- **The gradient audit called a loss missing whose parts were all frozen.** Every audit on the cluster would have failed.
- **The comparison of CPU and GPU covered V3 only**, with 1e-6. It now covers eleven V5 networks as well, at 1e-7 absolute and 1e-5 relative.
- **Gains at early horizons were divided by too much**: the least reference loss was a tenth of the largest one and not 0.0001 (B5-062). The first round of this pass had missed it, because the test read a constant of V3 and not the function of V5. After that every
  number in the code was looked up in the plan as well.
- **The domain code read eight states of a support asset** and not the mean of all (B5-063).
- **All labels of gains of Nonastreda were lost**, because the asset was read out of the ID of the query (B5-054).
- **The audit of a finished network looked at one data set**, CWRU, and called parts for pairs, bins and horizons dead that cannot matter there. On the cluster this would have failed the audit of every arm of V3. It now looks at every data set, for leaks too
  (B5-065). It also counted labels of the support of an episode, which no loss judges (B5-066). A small campaign on the real recordings of Nonastreda and CWRU had shown both; its audits of V3 and V5 now find no problem, and a new process repeats the forecasts. The audits of V3 and V5 find none on MATWI, NASA and XJTU-SY either, and there the chain ran up to
  the seal, the scores and the report.
- **A step that was killed after its results could never be finished** (B5-067). A teacher forecasts for minutes after its weights are written, so the time limit of a job would have hit this sooner or later. Seen in a second small campaign, on MATWI, NASA and
  XJTU-SY.
- **The audit kept the graphs of all losses at once** and ran out of memory on the long histories of XJTU-SY (B5-068). Seen in the same campaign.
- **The report said that no job had failed** when an audit had crashed: it read only the last word of each step, and a crash leaves none. It now asks the list of failures as well, and names what never began because of it.

The tests themselves were tested: 38 errors were put into the formulas of a clone, one at a time, and the plan tests had to notice them. They noticed 34. The other four formulas were right, but without a test of their own: cutpoints of grades in the heads, the
divergence of wear flows, the mean divergence of the latent evidence and the binary score by a horizon. Each now has one, and all 38 are noticed.

Where the code departs from the wording, with the reason in `DECISIONS.md`: two decoder blocks where there is no graph (B5-047), bins of 1800 s for XJTU-SY in the tables of V3 (B5-048), the strength of the local correction in the arm `field` (B5-050), one seed for
comparisons outside the hypotheses, on the owner's request (B5-052), no division by 1e-6 for a field without spread (B5-059), four numerical choices (B5-060), laws of onset that are combined in the intensity (B5-061), eight states per support asset inside an update (B5-063), and numbers that the plan leaves
open (B5-064).

## Use of the GPUs on Ruche (1 January 2027)

The owner asked to fill the GPUs, to save time, and to avoid the nodes that broke under the earlier project. No network, loss or registered setting changed; decisions B5-069 to B5-073, B-041 and B-042.

- **The processor was the limit, not the GPU.** Every fit opened, judged and fingerprinted its recordings again for every batch. This is now done once per GPU for all fits. A batch of Nonastreda takes 133 ms of processor time instead of 387 ms, and is the same bit by bit.
- **The token job computed on the processor** while it held a GPU. It now uses the GPU, 64 recordings at a time.
- **A GPU is filled by what each kind of fit needs**, as measured by the profile, and no longer by a fixed number of fits. Several campaigns can share the GPUs, so none waits for the end of a wave.
- **Broken nodes** `ruche-gpu13` and `ruche-gpu16` are excluded everywhere. Every job tests its GPU first, and a farm whose GPU breaks moves to another node by itself, once.
- **One first job** instead of three: tokens, check and profile.

How much of this reaches the cluster is not known yet: throughput and use of an A100 are what the profile measures.

## Open

- Everything on a GPU: precision, memory, speed, and all campaigns. The job files wait for the owner.
- The text encoder learns in the three native arms (B5-058). It was never run on this laptop: the tests use a small double with its interface, and the test with the real one runs in the first job on the cluster.
- Onset of faults has no annotation, and no cohort is untouched. All later results are exploratory for the ten Nonastreda tools.
