# Track A protocol, registered before any candidate was scored

Written 25 December 2026 on branch `step-18-a-progression`. Results are appended in [RESULTS.md](RESULTS.md); this file changes only by dated additions at the end.

## Question

At the same present damage, does a tool's history of force, photos and text improve the forecast of how its wear goes on? And does that carry over to the remaining life?

Everything on the ten Nonastreda tools is **exploratory**. They have been scored several times in steps 7 to 16. A confirmation needs tools that nobody has seen (E10).

## Development splits

One split for each tool, ten in all: fold *f* forecasts the test tool of fold *f + 1* (fold 9 forecasts that of fold 0). The model is fitted on the other eight tools. The test tool of fold *f* stays sealed: neither its readings nor its endpoint are used. This rule was fixed before scoring and uses no outcome. The splits are 10 of the 90 inner splits of step 9, so numbers compare with other inner results only on the same pairs of fold and tool.

The outer forecasts of step 10 are not repeated, and no candidate is scored on outer splits.

## Outcomes and scores (lower is better for all)

| Name | Outcome | Score |
|---|---|---|
| **Primary: path** | raw wear 200, 400 and 800 s later minus raw wear now, at the gaps that really occurred | energy score of the joint forecast, reading error included, divided by the spread of the changes on the training tools and by the root of the number of supported horizons |
| Dependence | the same | variogram score with power 0.5, reported beside the primary score |
| Event | registered smoothed endpoint at 110 um (`power-110`, 357 queries), from the survival curve after the endpoint bridge | negative log probability in 60 s bins; mean absolute error in s; 90% interval score, coverage and width; Brier score at 300 and 600 s |

The first passage of the latent wear, without the bridge, is scored in the same way and reported beside the event score. The two are not the
same event: the registered endpoint is the crossing of a smooth curve through all readings of a tool.

The later reading is the nearest one inside +-min(20%, 75 s) of the horizon, the earlier one on a tie. A horizon without a reading is missing: it is neither interpolated nor counted as a success. Queries are averaged within a tool, then tools with equal weight. Seeds 17, 43 and 101 are averaged within a tool before tools are compared. Uncertainty: 10,000 bootstrap draws of tools, the largest effect of leaving one tool out, and the exact sign-flip test.

## Primary comparison (A-H1)

| | |
|---|---|
| Hypothesis | the progression proxies improve the path score at matched damage |
| Candidate | `full` |
| Control | `level_only`: the same reader, process, graph and law, with the 200, 400 and 800 s proxies, and the description of the recordings, hidden from the law and from the history (addition 45) |
| Regime 1, measured anchor | both are told the same raw reading of the present wear of the tool; it is conditioned on once and its error is not added again. The reading is that of the query itself and never a later one |
| Regime 2, sensors only | both use the wear distribution of `level_only`; only the rate comes from their own evidence |
| Direction | control minus candidate; positive favours the candidate |
| Null control | proxies exchanged between tools at matched damage, and rotated within a tool among passes of the same block |
| Supported if | the mean improvement is positive, its 95% interval excludes zero in regime 1, and no single tool reverses the sign |
| Refuted if | the improvement is zero or negative, or the exchanged proxies do as well |

No candidate is chosen for the primary claim by its score. `full` is the registered model whatever wins.

## Secondary comparisons

| ID | Hypothesis | Candidates | What would refute it |
|---|---|---|---|
| E0 | the new pipeline is comparable with the old one | elapsed life, static inspection baseline and the step 9 inner forecasts on the same pairs | pairs or eligibility differ |
| E1 | learned observables beat fixed ones | `full`, `ridge`, `clock_only` | the clock alone does as well |
| E2 | rate supervision adds future skill | `full`, `level_only`, `damage_only`, `align_off`, `align_unconditional` | better wear reading without better future wear |
| E3 | the history graph improves the law of a fresh reading | `full`, `no_history`, `graph_shuffled`, `gru_d`, `transformer`, `late_fusion`, windows 8 and all, ranks 0, 4, 8 | shuffled neighbours do as well |
| E3b | graph and proposal are two different things | 2 x 2: history on or off, proposal on or off, at the same particles and at the same time | the proposal changes the converged score |
| E4 | the rate changes during a tool's life | `static`, `clock_125`, `clock_150`, `clock_200`, `ou`, `full`, `fleet_rate`, `dispersion_mean` | the gain disappears with more particles or finer steps |
| E5 | a physical path forecasts life as well as a direct life model | `full` (this is the state-only law: it has no factor for total life), `direct`, `ratio`, `mixture` | the mixture does not beat fixed weights |
| E6 | late evidence belongs at its origin | replay, dated at arrival, counted twice, independent product | duplicates change the output |
| E7 | the forecast survives missing sources | all eight combinations of signal, vision and text | what is left is only the clock |
| E8 | a shared process helps a new data set | local, pooled, shared process, partially pooled, no borrowing | no gain at the same number of reference tools |
| E9 | synthetic tools help real ones | `synthetic_tools`, `broken_tools`, `repeated_tools`: the same 30 further training steps with eight more tools, drawn from the fitted model, drawn with the readings of a tool of another speed, or real ones again | no gain over both controls |
| E10 | the result holds on new tools | prospective cohort | **blocked**: no such cohort exists |

Secondary results are descriptive. They are reported with the same intervals and without a claim of significance. The primary comparison runs
with all three seeds; every secondary one runs with seed 17 and is compared with seed 17 of its control. The control is `full`, except where the
candidate list names another one: `dispersion_mean` has no gradient in the forecast stage and is therefore compared with `likelihood_only`.

## Fixed before scoring

- Settings of `full` in the campaign: [registered.yaml](../../../configs/research/a/registered.yaml), which differs from the development configuration [full.yaml](../../../configs/research/a/full.yaml) in its splits and in strict exports only; candidates as differences to it: [candidates.yaml](../../../configs/research/a/candidates.yaml). Nothing in them was tuned on a held-out tool.
- Number of training steps and epochs: chosen inside the training tools.
- 1,024 weighted states resampled into 1,024 paths for scoring. Doubling both must change the 300 and 600 s risks by less than 0.01 and the median by less than 5 s for 95% of the queries; if not, that is reported.
- A forecast that fails numerically stays in every denominator.

## Choices made on training tools only

Diagnostics on the eight training tools of the split of fold 4. No forecast of a held-out tool was made for them.

- Differences to the first one to four readings of a tool were tried as further inputs of the reader. Joint out-of-tool error of the wear:
  17.0 um without them, 17.0 to 17.6 um with them. The reader keeps the readings as they are.
- The observation law starts from closed-form regressions on reference trajectories, and a rate reading has the prior of saying nothing. With
  the first version, a rate reading without any content kept a slope of 0.9 ([test](../../../tests/research/a/test_a_train.py)).
- Steps of the dynamics and of the law, and epochs of the reader, stop where training tools left out are served best.

## Known limits, stated in advance

- The meaning of the four blocks B1 to B4 is an inference (D-008 and later). The main analysis pairs any two readings; the same-block analysis is a sensitivity check.
- No repeated readings of one state exist. The reading error is estimated together with the process.
- The generated sentences repeat the sensors. They count only when their recording is missing.
- Learning rates of the physical stages are higher than the 1e-4 proposed in the specification: at 1e-4 and one step per pass over eight tools, parameters cannot leave their start within 60 steps. The values used are in the configuration.
- The alignment and ranking terms act in the reader stage. In the forecast stage the encoders are frozen, so these terms have no gradient there. A run with all five terms and trainable final blocks is part of the GPU pilot.
- The bridge has three parameters and is fitted on training tools whose wear process has seen them; only their readings are out of tool.
- The gate of the mixture is fitted on forecasts of nested models that exclude the tool. The readings of that tool come from the cross-fitted reader, whose scale was calibrated on all training tools.

## Additions of 25 December 2026, before any candidate was scored

Found with the first fitted row (split of fold 4). The checks used the readings of its eight training tools and, for the numerics only, the
sensor readings of the tool to forecast. No outcome of that tool was read and no score was computed. The row is discarded.

1. **The filter collapsed.** One ancestor survived, and another random stream moved the median by up to 1,744 s. Every particle carried one
   sampled value of the lasting error of each source, and that value could never change. The lasting error is now integrated out exactly
   inside each particle, with statistics that are updated reading by reading. Regression test: on a biased source the log evidence of
   repeated runs spread by 17.4 before and by 0.3 after ([test_a_bias.py](../../../tests/research/a/test_a_bias.py)).
2. **The lasting error wanders.** Errors of consecutive readings of a tool correlate by 0.3 to 0.9, those of distant ones much less. A
   constant error made the 200, 400 and 800 s readings far too confident. The error now fades with cutting time, with one rate for the wear
   reading and one for the rate readings of each source, learned with the law.
3. **The lasting error enters linearly.** It no longer feeds the network of the law: only then is the integral exact.
4. **Cells instead of nodes.** The persistent rate is covered by equal cells of its prior, with particles spread inside each cell. Fifteen
   Gauss-Hermite nodes, the reference named in the specification, are 0.8 off in log evidence on a test case where 61 nodes and 15 cells
   agree. Nodes remain available as the reference.
5. **E1b, a further secondary comparison:** the last two encoder blocks trained with the whole objective, low rank 4, 8 and 16 or in full
   (`joint_lora_4`, `joint_lora_8`, `joint_lora_16`, `joint_blocks`), against `joint_frozen`: the same steps with frozen blocks. Refuted if
   `joint_frozen` does as well.
6. **Rate readings are relative to a reader's own training tools.** A reader fitted without a fast tool has seen slower tools on average.
   Its rate readings were therefore too low exactly for the fast tools: between the training tools they correlated with the true residual
   change by -0.3 to -0.7 for every source, while the correlation within a tool was 0 to +0.25. The law learned negative slopes from this,
   a rule that cannot hold for a new tool. Every reader now predicts deviations from the mean of the tools it is fitted on. Regression
   test: readings without content correlated by -0.67 before the change ([test_a_readers.py](../../../tests/research/a/test_a_readers.py)).
7. **Steps of the law:** at most 400 instead of 200, still stopped by training tools left out. Learning rates 0.002 and 0.005 were compared
   on training tools; 0.002 stays (best held-out value 0.29 against 0.43 per reading, lower is better).

## Additions of 26 December 2026, before any candidate was scored

After addition 7 the forecasts of the same row still depended on the random stream: the median life moved by 96 to 181 s and the wear estimate
by up to 50 um. The checks again used the readings of its training tools and, for the numerics only, the sensor readings of the tool to
forecast. No outcome was read and no score was computed.

8. **Four lasting errors per source instead of two.** The three rate readings of one recording are nearly collinear. With one shared lasting
   error for the three, a constant offset in one of them could only be explained by wear: an offset of 5 um moved the wear estimate by 13 um.
   Each of the four coordinates now has its own lasting error, still integrated out exactly; the same offset moves the estimate by 0.09 um
   ([test_a_bias.py](../../../tests/research/a/test_a_bias.py)).
9. **A floor on the passing error.** The fitted law claimed that some combinations of rate readings are exact to 0.01 to 0.04 of their scale. Eight tools
   cannot support that. The passing error of every combination is now at least a fixed share of its scale.
   *Rule for the share, registered before it is computed:* the eight training tools of this split are left out of the law two at a time; for
   0.05, 0.1, 0.2, 0.3 and 0.4 the filter reads the sensors of the tools left out and is scored by the log density of their measured wear at
   every pass. Chosen is the largest share within one standard error of the best, paired over tools
   ([choose_floor.py](../../../scripts/research/a/choose_floor.py)). Until then the value is 0.2, set by hand.
   The choice uses the tools of one split and is then used in all splits, where some of these tools are the ones to forecast. It is one number
   for the numerics of the law and is the same for every candidate and control.
10. **Usual growth of a rate reading.** The mean of a rate reading may now depend on wear and exposure directly. Before, this common trend
    hid the part of the reading that tells tools apart, and its fitted slope was zero or negative at 400 and 800 s.
11. **Eight candidate steps per particle.** Each particle proposes eight steps, three of them 3, 10 and 30 times as large, and keeps
    states by their exact weights. A jump that the model almost never draws is then found by the filter instead of by one lucky particle.
    Against the exact answer, the error of the log evidence is 0.54, and 1.47 with the same number of states from the model alone
    ([test_a_filter.py](../../../tests/research/a/test_a_filter.py)). Training keeps one candidate: choosing among
    eight biases the gradient by 40 %.
12. **Diagnostics of the primary pair.** Two readings of the same forecasts, reported next to the primary comparison and never used to choose:
    the error of the expected wear exactly 8 and 16 passes later (the measure of step 16), and the energy score at 400 and 800 s with both
    readings taken at the same block. The stored path now reaches 3,200 s instead of 875 s for this; its first part is unchanged.
13. **Eight paths per stored path.** The life curve of a forecast now comes from 8,192 paths instead of 1,024; 1,024 of them are stored for the
    path scores. Between random streams the median life at the first pass moved by 37 s before and by 13 s after.
14. **Result of the choice in 9:** 0.2. Mean log density of the measured wear of left-out training tools, larger is better: -4.99 (0.05), -4.84 (0.1),
    -4.72 (0.2), -4.84 (0.3), -5.06 (0.4). No larger share is within one standard error of the best
    ([choice-floor.json](results/choice-floor.json), computed at commit `dfe708e`).
15. **A known weakness, left as it is.** With 0.2, the 90% intervals of the wear estimate cover 83% of the readings below 110 um on the left-out training
    tools, and only 52% on the worst one (T1). Errors of different sensors on one tool correlate by 0.2 to 0.5, which the law treats as independent.
    Halving the weight of every reading raised the coverage to 91% and the log score by 0.05; no further knob was added for that. These numbers come from
    a diagnostic on training tools, not from a registered comparison.
16. **How the work of the filter is spent: rule, registered before the figures are computed.** The convergence ladder of the pilot row (commit
    `c3dfa885`, seven queries, no outcome read) gives risks within 0.007 for 256 against 2,048 particles per cell, but 0.013 for 30 against 60
    cells, and medians that move by 17 to 160 s at the hardest query. The target of 5 s for the median is therefore **not met** and will be
    reported as such. To choose between more cells and more particles, the same row is forecast with four random streams for seven settings
    ([filter_noise.py](../../../scripts/research/a/filter_noise.py)). *Rule:* among the settings with at most twice the present 7,680 states, take
    the one with the smallest spread between streams of the 300 and 600 s risks, averaged over the queries. The present setting (30 cells of
    256) stays if the gain is below 20%. The same setting is used for every candidate and control.
    *Outcome, 26 December 2026:* 60 cells of 256 have the smallest spread of the risks, 0.0026 against 0.0063 at present, a gain of 59%.
    They are used from now on. No candidate had been scored. Figures: [R2](RESULTS.md) and [filter-noise.json](results/filter-noise.json).

## Further additions of 26 December 2026, before any candidate was scored

An audit against the specification found items that were missing. Each is added with the section it comes from. All run with seed 17 against
`full` unless said otherwise, on the scores of the table above; they are descriptive like every secondary comparison. "Refuted" means: the 95%
interval of the paired improvement over the ten tools does not lie above zero.

17. **Places on the tool (2.2, 3.1, C1).** `block_offsets`: a reading of the wear and of the tool photo may show more or less than the tool
    as a whole, by the block of the pass. The offsets sum to zero, are partially pooled between tools, and a forecast of a later reading uses the
    offset of the block that is due then by the order of the passes so far. `static_offsets` is the same with a static rate, `offset_growth`
    lets the offsets change with exposure (the branch in which places wear at different rates). Several wear states, one per edge, stay
    **blocked**: nothing verifies that the blocks are edges. *Failure:* no better path energy than `full`, or a dynamic gain (`full` against
    `static`) that vanishes when both have offsets (`block_offsets` against `static_offsets`); the second would say that the dynamics had
    only followed the order of the blocks.
18. **Errors that sources share (B5).** `bias_none`, `bias_source`, `bias_all` replace the lasting error per family by none, one per source, and one
    for all sources together. `half_evidence` counts every reading half. `graph_agreement` lets the graph weigh a reading by its distance to the
    other sources; its weight starts at zero because a real change also makes sources disagree. *Failure:* no gain in the event log score.
19. **What the reader learns from (1.3, B4, D1, 4.2, E1).** `from_scratch`: small encoders for signals and images trained on the same recordings, no
    pretrained one, text by its numbers. `described`: ridge on physical signal bands, the geometric band height and colours. `numbers_only`: text
    without its embedding. `no_ssl`, `source_ssl`: no self-supervision, and none across sources. `tolerance_5`, `tolerance_20` (um, matching of
    damage), `align_weight_1`, `rank_weight_0`, `rank_weight_1`, `nuisance_weight_0`, `nuisance_weight_01`; with `align_off` these are the grid of D1.
    `energy_only`, `event_only`, `proxy_0`: one term of the forecast objective left out at a time. `worst_tools`: half of the weight on the worse half
    of the tools. *Rule for `worst_tools`:* it counts as more robust only if the mean over the three worst tools improves and the mean over all tools
    gets worse by less than 2%. `static_level_only` completes the 2 x 2 of rate supervision and dynamics with `static`, `level_only` and `full`.
20. **A learned proposal for the wear itself (2.3, C3).** `proposal_gamma` against `proposal`. It changes how the filter searches and not what it
    computes. *Failure of the claim of efficiency:* no larger effective sample size at the same time. *Failure of the implementation:* a change of
    the forecasts beyond the difference between two random streams.
21. **Records that are missing for a reason, and clocks in doubt (B2, 1.1).** Force is missing at 134 of 512 passes, the same ones whose clock was
    copied from another pass. A release model (logistic: exposure, the pass before, wear) is fitted on the training tools. `masks-alone`,
    `masks-and-content` and the natural forecast are compared; then the severity is set to -2, -1, +1 and +2 per 100 um and the change of the 300 and 600 s
    risks is reported. No identification is claimed and nothing is reweighted. `copied-80`, `copied-120`: copied durations 20% shorter or longer;
    `gaps-out`: filled gaps do not count as cutting. *Failure of the main result:* the sign of the primary improvement changes under one of them.
    `independent-product` (E6): the posterior of every family of sources alone, multiplied as if independent.
22. **What the features reveal (B4).** Fresh nonlinear probes on the 32 damage and the 32 rate features predict the block, injected noise and, on
    training tools only, the third of life. Control: the same probe on level and exposure. The forecast tool is used for its block names and
    injected noise, never for its wear. *Reported as a failure of the separation:* rate features that tell the block better than the control by more
    than 0.05 balanced accuracy. A probe that finds nothing certifies nothing.
23. **Cutting conditions that are not in the files (B2, E2).** The data paper states one tool type, C45 steel and one spindle speed and feed
    for all ten tools ([Data in Brief 62, 111905](https://doi.org/10.1016/j.dib.2025.111905)). [conditions.py](../../../scripts/research/a/conditions.py)
    checks this and asks what not knowing the values costs. *A, prediction:* the lowest line of the cut differs between tools by less than 0.1%, and the
    share of a turn in the cut by less than 0.05. If not, the tools were not used at one setting and every pooled rate is in doubt. *B and C:* NASA
    and MATWI, one tool's settings hidden at a time. Score: log density of that tool's log wear rate with the setting known, estimated from the
    load of its first three passes, and hidden with a wider spread between tools. *An estimated setting is used in the transfer study only if* it beats
    the hidden one in both datasets. In the transfer study the spread assumed between datasets, 0.5 in log rate, is also run at 0.25 and 1.0.

## Extension: a learned degradation memory (asked for by the owner on 26 December 2026)

24. **Question.** Can two tools with the same wear and the same present rate have different futures that depend on what they went through, and is
    that visible in ten tools? The V3.1 model is the direct control and is nested exactly: with its output at zero the memory changes no bit of a
    forecast ([test_a_memory.py](../../../tests/research/a/test_a_memory.py)).
    *Model* ([memory.py](../../../wp12_research/memory.py)): 32 coordinates per particle, `dM = rho (tanh f(M, W, v, C) - M) ds + sqrt(2 rho) U diag(g) dB` with
    two residual blocks of width 128, noise of rank 4, relaxation times from 0.1 to 4 ks; `log r = mu + u + v + alpha tanh(h(M) - h(0))` with alpha below 1. Every
    reading enters as evidence once. The memory is fitted on top of the finished V3.1 process by the likelihood of the training tools' raw wear, for
    as many steps as help two training tools left out; none is a possible answer and gives V3.1 back.
    *Candidates, seeds 17, 43 and 101:* `memory` against `full`. *Controls that say why, against `memory`:* `memory_forgetful` (as large, but a function of
    the present state alone), `memory_no_diffusion`, `memory_8` (8 coordinates), `memory_unread` (readings show nothing of it beside the rate),
    `memory_cde` (the rival: a neural controlled differential equation driven by the earlier readings).
    *Scores:* path energy in both regimes of the primary comparison (first), event log score (second).
    *Validation before any real score:* made-up tools whose rate depends on a hidden load history, and made-up tools whose rate does not; the
    memory has to win on the first and must not win on the second. *Supported if* `memory` improves the path energy with an interval above zero, no
    single tool reverses the sign, and it also beats `memory_forgetful`. A gain that `memory_forgetful` shares is a gain of capacity and not of
    memory. *Refuted if* the improvement is not above zero; that is then reported as the result, and `full` stays the model of the primary claim either way.
    What the coordinates mean (heat, instability, a worn surface) is not claimed.
25. **Made-up tools whose truth is declared (D2, step 2).** The worlds and checks are fixed in [worlds.py](../../../wp12_research/worlds.py): a rate effect or none, wear that
    speeds itself up or not, a hidden past that the signals show, that they do not show, or none, cameras that read differently, tools withdrawn early, recordings lost with
    the wear or at random, late photos, copies, a signal that says nothing, and tools that live longer than all before. One cohort has ten tools to learn from and eight
    others to forecast. A treatment is *found* better if the 95% interval of its paired gain over the eight tools lies above zero.
    *Expected:* found in most cohorts where the check says so, and in at most 10% of the cohorts where it says not. A check that fails its expectation is reported and
    limits the claim it stands for: without `past` found, no gain of the memory on real tools is interpreted as memory; with `no-past` found, none is either.
    Ten cohorts per check at ten training tools; `past`, `no-past`, `acceleration` and `no-acceleration` also at 30, to see what more tools would bring.
    This replaces the two cohorts of the earlier plan (rate effect or none), of which only trial runs exist.
    *Added before any of these cohorts was computed:* D2 also asks for "a setting where transfer is harmful". Two data sets are made; one lends its wear law, of the other
    two tools are graded and eight are forecast. `lent`: both wear by the same law, borrowing has to help. `lent-foreign`: the lender wears 4.5 times as fast, its law as it
    is has to do harm. `lent-guarded`: the same, and the law moved toward the own tools has to limit the harm. `lent-not-better`: it must not be found better than the own tools alone.
    The check `twice` is scored by the interval score of the 90% band of the present wear against the true wear; the distance of the coverage from 90%, planned before, takes only
    a few values in one tool. One trial cohort of the loans (seed 900, not among the registered ones) was looked at to test the code.
26. **Reading wear on a device that was never seen (E2).** Photos come from four devices: three mountings of one camera in MATWI (set 1; sets 2 to 13; sets 14 to 17 without
    the double insert of set 17) and the microscope of Nonastreda. Reading: log wear on one feature of a photo, by a calibration whose shift and scale differ between
    devices and are drawn from a common law ([devices.py](../../../wp12_research/devices.py)). Features: the height of the worn band against the tool's own unworn flank (needs no
    label), the same band by a layer learned on the source devices, and a ridge on whole-photo tokens without any reference ("semantic").
    Treatments with 0, 1, 2 and 4 labelled reference tools of the new device: `none` (a new device is like the old ones), `shift`, `shift and scale`, `local` (the reference
    tools alone). Score: mean log density of a tool's log wear readings; next to it the error and the coverage of the 90% interval. Reference sets: up to ten draws, nested.
    *Unseen hardware:* sets 14 to 16 and all Nonastreda tools. *Unseen settings on known hardware:* stainless steel on the second mounting (sets 12 and 13) after steel C45 alone.
    *Supported if* `shift and scale` has a better log density than `none` and than `local` with 1 and 2 reference tools on Nonastreda, with an interval above zero.
    *Refuted if* `local` is as good: then nothing about a camera carries over. The pixel size of Nonastreda is not documented, so the "measured pixel scale" of
    E2 can be given only for MATWI, where all mountings share one camera: there it is what `none` assumes.

## Corrections and additions after a second audit, 26 December 2026, before any candidate was scored

On the owner's request the whole specification was read again and compared with the code number by number. Widths, masks, temperatures, equations and
weights that are fixed there are now checked by [test_a_spec.py](../../../tests/research/a/test_a_spec.py). What was found to be smaller or simpler than
written is corrected here. The corrections change the readers, so all rows are fitted anew; rows fitted before are discarded unscored.

27. **Reader (1.3, B4, D1).**
    - *Length of the self-supervision.* It ended after 20 epochs whatever happened, while the loss was still falling in every stored reader. It now runs for at most 60, on
      the training tools without two of them, and ends after ten epochs without a gain on these two. The reader that is kept starts afresh and uses all training tools for
      the best number of epochs.
    - *Next-event loss.* The target of the teacher is normalised, as the masked-token loss already was; otherwise a teacher whose outputs shrink lowers the loss.
    - *Nuisance penalty.* Both parts are first freed of what wear, its square and the sixteen metadata explain, by a ridge fitted on the other tools of the batch.
    - *Small things:* the layer norm inside the residual bottleneck, the hidden layer of the nuisance head, and signal patches at the end of a recording, which count if any
      of their samples is valid.
    - *New candidates:* `soft_matching` weighs a pair by the error of its wear readings instead of by a fixed tolerance alone. `reader_lr_low` uses the 1e-4 of the
      specification; the primary keeps 3e-4.
28. **Relaxation of the transient rate (2.2, C1).** It was fixed at 1 per ks. It is now profiled over 0.25, 0.5, 1, 2 and 4 on the training tools of every split: four fits per
    value, each without a quarter of the tools and judged on their raw readings. *Rule:* 1 stays unless another value is better by more than one standard error over the tools. Values
    within one standard error of the best are reported as equivalent, because a slow transient and a lasting offset look alike. One profile serves all seeds. *Controls:*
    `relaxation_fixed` (1 without a profile), and against it `slow_transient` (0.25) and `fast_transient` (4). *Failure:* the sign of the primary improvement differs between them.
29. **Joint forecast stage (4.1, 4.2).** It took 30 steps at a constant rate. It now takes up to 120, with a warm-up over five rounds of the tools and a cosine down, and ends where two
    training tools left out are served best; these two are unknown to the reading law from which the watched steps start. Then all training tools are used for the same number of steps. The
    rate is 3e-4; `forecast_lr_low` uses the 1e-4 of the specification. The random numbers of this stage no longer depend on what ran before it.
30. **Further sensitivities.** `wear_error_4` and `wear_error_12`: the error of a raw wear reading set to 4 and 12 um instead of estimated (D1). `foreign_force`: a force
    reading may have nothing to do with the tool (E3, contamination). Its law is then a mixture with the readings of all training tools; the share starts at 5% and is fitted, and a reading taken
    for foreign changes no state. *Failure:* no better event log score, or a wider interval at the same coverage.
31. **Further scores and diagnostics of the primary pair, none of which decides the claim.**
    - Log density of the joint change of the wear, reading error included (`log_density`), and the CRPS at every later reading that exists, not only near three horizons (2.4, 4.2).
    - `history-only` (3.3): every reading is replaced by the one before of the same source. If this does as well as the natural forecast, a fresh reading adds nothing to the history.
    - Stage `conditioning` (3.3): how much of each proxy a ridge on the history alone rebuilds, on wear and exposure alone and on both, over tools left out; and how far errors of successive and
      of simultaneous readings still correlate once state, history and lasting error are taken off. *Reported as a failure of the conditional law:* a correlation above 0.2 that the law does not contain.
    - The trade-off between future wear and life over all training objectives (4.2) as a table of the candidates that no other one beats in both. The primary model does not change by it.
    - Signed error of the forecast life against exposure for every tool, all seeds, by [figures.py](../../../scripts/research/a/figures.py) (E3).
32. **Long-lived tools (E3).** The three tools with the longest recorded cutting time are forecast by models that never saw another one of them (`long-lived held`), and by models that lack as
    many other tools (`others held`), seed 17. The clock alone chooses the tools. *Reported:* the loss from having no long-lived tool to learn from. Three tools carry no interval.
33. **One long step instead of many short ones (4.1).** Stage `resolution` compares 1, 2, 4, 8 and 16 substeps and the learned long step with the fitted fine process: at durations it was trained
    on, at 0.32, 0.40 and 0.48 ks out of a band from 0.3 to 0.5 ks that is left out of its training, and at 1.2 ks, longer than any it saw. Each is also cut into unequal parts (0.15, 0.5 and 0.8 of the way) and
    compared with the uncut step. *Accepted if* no probability of the wear being below 90, 110 or 130 um is off by more than 0.01 and no 5, 50 or 95% quantile by more than 0.5 um, beyond the
    difference of two runs of the fine process. These two bounds are ours; the specification asks for measured errors and names none. The time saved is reported apart. No forecast uses the long step.
34. **Smaller repairs.** A covariance that needs a larger jitter gets it alone and is counted in the forecast's record (C3). The made-up worlds also report how well the hidden rate and wear are recovered,
    next to the gain in the forecast (4.2: latent against predictive recovery). The learned law that the transfer study lends (E8) has its relaxation profiled as in 28; that study is therefore
    computed again. The reported tables of E8 stand until then.
35. **Where the width of a forecast comes from (2.3, C3).** Stage `uncertainty` reports, for the early, middle and late third of a tool's record, five parts of the 300 and 600 s risks, of the mean
    life and of the wear change after 400 s: the particles of the filter (four streams), the simulated paths (four streams for each), the fitted parameters (the three seeds of the same row), the few
    training tools (the average log rate moved by one standard error of a mean over them), and the forecast itself, whose variance is split into the present wear, the lasting rate of
    the tool and the future. Wear and rate are tied by the posterior, so both orders of knowing them count half. Descriptive; run on the primary rows of `full`.

## Corrections after an audit against the wording of the plan, 31 December 2026, before any candidate was scored

Two auditors who had not built the code compared every line of the plan with what the campaign builds. [demands.csv](plan/demands.csv) holds their verdicts, [departures.csv](plan/departures.csv)
what stays different and why.

36. **The learned proposal is on.** `full` trains and uses the proposal of 2.3 (60 steps). Before, every registered row drew from the transition; the arms `no_proposal` and `no_proposal_rank_0`
    now stand for that, and `proposal_gamma` adds the proposal for the wear itself. The converged forecast must not depend on it (E3b).
37. **The shuffled graph is shuffled.** The control `graph_shuffled` now permutes neighbours, their relations and the features of the edges among all readings that are admissible. Before, the
    relations stayed with their places, and for short histories hardly anything changed.
38. **Lost readings are lost.** In the robust training (4.2) a reading is taken away, delayed or changed before the graph reads it. Before, it still acted through the history of later readings.
39. **Pairs of similar age.** Two readings are ranked by their later change only if they lie within 10 um of wear and 1 ks of cutting time. On the training tools of three splits that keeps
    about two thirds of the pairs and nearly the same number of effective tools.
40. **The usual change is cross-fitted.** The baseline of present wear and exposure, beyond which a reader predicts, is fitted without the tool whose target it makes (3.1).
41. **The null control of A-H1 has rows.** `exchanged-between`, `exchanged-within` and `exchanged-none` are circumstances of `full` in wave 3. *Rule, fixed now:* the claim falls if exchanging the
    proxies between tools at the same wear and age costs no more than exchanging them within the tool.
42. **What the control is asked in the campaign.** `full`, `level_only` and `memory_bridge` with three seeds on one split per tool in waves 1 and 2, all feed masks and the exchange in wave 3,
    `damage_only`, `no_proposal`, `clock_only`, `numbers_only` and `from_scratch` in wave 4; outages, delays of 2 and 8 passes and copied clocks too in wave 3. All other arms and pairs are wave 5, optional.
43. **Smallest effect worth having:** a tenth of the path score of the control ([decisions.py](../../../wp12_research/decisions.py)). It was in the code and is now written here.
44. **What a loss term is divided by.** Its mean absolute size over eight batches of training tools before the first update of the stage (4.2), at least 0.0001, in the reader, forecast and joint
    stage. Before, the size in the first batch alone set the balance of the terms. Named `references` in the settings. A batch without a pair of similar tools is left out of the mean, and the density of
    the readings counts as the score of the complete sequence.
45. **`level_only` reads levels only, by every route.** Its history no longer sees predicted changes, their spread, the description of a recording or
    its quality (blur, saturation, clipping, missing samples: measured on its content, and blur follows the wear). Until 31 December only the likelihood hid
    them, so the control of A-H1 still had rate evidence of all earlier passes. No row had run.
46. **Alignment, too, compares similar age** (1 ks), as the ranking does since addition 39.
47. **A photo that would arrive after the last pass is lost** in a training view, not delivered with the last pass.
48. **The rule of addition 41 is computed directly:** `exchanged-between` against `exchanged-within`, on the page of V3.1.
