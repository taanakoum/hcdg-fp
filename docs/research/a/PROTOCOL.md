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
| Control | `level_only`: the same reader, process, graph and law, with the 200, 400 and 800 s proxies hidden from the law |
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

- Settings of `full`: [full.yaml](../../../configs/research/a/full.yaml); candidates as differences to it: [candidates.yaml](../../../configs/research/a/candidates.yaml). Nothing in them was tuned on a held-out tool.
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
