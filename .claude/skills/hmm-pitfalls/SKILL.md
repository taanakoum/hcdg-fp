---
name: hmm-pitfalls
description: Errors and dead ends from the HMM-model project (WP09) that apply to hcdg-fp, with the evidence. Read before designing or training a head, choosing a comparison, calibrating intervals, or interpreting a wear or remaining-life result. Update it when hcdg-fp evidence confirms or contradicts an entry.
---

# Pitfalls from the HMM-model project

Numbers are that project's results at `af87d7f`, or `d82e40c` for the gamma-process lab. They are context, not
hcdg-fp results. Paths are inside `external/HMM-model` unless marked `d82e40c`.

## What limited accuracy

1. **Wear level was learned, wear rate was not.** Forecasts gave every tool about the fleet's average life. 49% of the
   squared error was a constant offset per tool (`docs/final/ROOT_CAUSE.md`).
   Do: judge a head by within-tool error and wear changes, not only by average wear error.
   Confirmed here, with a way out: force does not measure wear, but it predicts total life (606 to 388 s, D-052).
2. **Reading noise destroys the rate.** Adding 10 µm of noise to measured wear raised life error from 497 to 612 s;
   20 µm made it as bad as elapsed life. A constant offset did little harm.
   Do: report noise within a tool separately from offset between tools.
3. **Neural heads overfit ten tools.** Held-out wear error: MLP 81 µm (force) and 50 µm (photo), ridge 42 and 34 µm
   (`d82e40c`, `hdp_lab/results/l2b.log`). Do: ridge first; a neural head must beat it on inner data.
   Confirmed here for a small network, token adapters and a graph network (D-038, D-057, D-059).
4. **Ridge strength chosen on one monitor tool is unstable.** Force ridge reached 215 µm error on T1. Do: choose
   strength by cross-validation over all fit tools, and limit predictions to the supported range.
5. **Contrastive alignment made wear prediction worse** (22.5 to 25-26 µm) and hardly reduced tool identity
   (`hdp_lab/results/l3.log`). Do: treat alignment as a late, optional test.
6. **Weighting late life more only moved the error** to early life (IT-002, IT-003). Do: use a lower quantile for
   warnings instead of biasing the forecast.

## Evidence and fusion

7. **Modalities never met.** Photos arrive on their own events and the log was marked as force-derived, so
   cross-modal fusion fired 0 times in 521 events (`docs/final/ROOT_CAUSE.md`). Do: count how often each factor is
   really used, and check it is not zero.
8. **One label for a mixed text source was wrong both ways.** The log contains force, photo and clock information.
   Do: track provenance by clause.
9. **Treating dependent readings as independent gave overconfident intervals.** Label-free gamma-process coverage was
   73-80% against 90% nominal before calibration. Do: model persistent offsets and correlation, and report coverage
   with width.
10. **Outage training matters for a learned fusion.** Without it, mean outage error rose by 53-91 s
    (`docs/baseline/IT001_DROPOUT_ABLATION.md`). Not so here: the filter leaves out what is missing, and training heads on a mix
    with outages changed the log score by 0.02 (D-075). Do: stand-in heads and input guards first, outage training only for a
    network that fuses sources.

## Comparison and scoring

11. **The same control had several values** (elapsed life: 700, 708, 745, 748 s) because scopes differed: training
    tools, folds, averaging. Do: recompute every control in the same run, on the same queries, with the same scorer.
12. **Partial folds were compared with full ones.** A1rwW+M3 has 456 s on folds 0-6 only; A1rwWF has 488 s there and
    526 s on all ten. Do: compare identical fold-tool pairs.
13. **An untrained output was read as a forecast.** First passage was about six times too short because no loss tied
    it to lifetime (H-003). Do: check the scale of every output against truth on inner data first.
14. **Elapsed life is nearly exact for average tools** (T2, T4, T9: 75-162 s) and very poor for extreme ones. Do:
    always show the per-tool table; a mean can hide losing on most tools.
15. **Tools with extreme lives (T5, T10) dominate means and make folds look unstable.** Do: show results without the
    most influential tool.
16. **Fitted corrections with two or more parameters overfitted eight tools** (affine correction: 704 s against 658 s
    uncorrected). Do: prefer one parameter or none.

## Labels and numerics

17. **End of recording was once used as failure.** Wear there ranges from 124 to 334 µm. Do: use the 110 µm crossing.
18. **32-bit rounding looked like a leak** in the causality probe (H-007). Do: run the filter in 64-bit and require
    exact equality for prefix tests.

## Maintaining this file

At the end of each step, mark entries that hcdg-fp evidence confirms, correct those it contradicts, and delete those
that no longer guide a decision.
