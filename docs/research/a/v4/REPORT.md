# V4: what is known so far

**27 December 2026.** V4 is written and tested on made-up tools. **No V4 model has been fitted on a real tool, and no forecast of a real tool has been scored.** This page
is the frame of the final report. The tables come from `--stage report`; nobody types numbers into it.

## Levels of evidence

| Level | V4 today |
|---|---|
| Code written | all 43 arms: 40 new ones, and step 16, V3.1 and V3.2 as references |
| Tested on made-up tools | every part; one complete run from the first fit to scored forecasts ([ARMS.csv](ARMS.csv), [requirements.csv](requirements.csv)) |
| Checked on a GPU | processor and GPU agree for the filter, the gradients and the futures of all three laws, on a laptop card in double precision. Not yet on V100 or A100 |
| Checked on real tools | nothing |
| Confirmed on new tools | nothing; such tools do not exist here |

## Questions and where their answers will stand

| Question | Hypothesis | Table of the report |
|---|---|---|
| Does the recorded history add something at equal present wear? | H1 | `matched` |
| Is the neural process better than V3.1? | H2 | `main` |
| Does that reach the remaining life? | H3 | `main`, scores of the life |
| Jumps, memory, relations, order of the changes | H4 to H7 | one table for each group of arms |
| Is the answer independent of the proposal? | H8 | convergence at 256 to 2,048 particles |
| Observation law, route of the gradient, rivals, calibration | H9 to H12 | one table for each group |
| Does every neural part learn? | III.1 | gradient audit |
| What happens without a source, with noise, delays, a wrong clock? | III.2 | interventions |

The words of the claims were fixed before the scores, in [PROTOCOL.md](PROTOCOL.md). A V4 that loses to V3.1, or a V3.1 that loses to step 16, is a valid outcome and is reported with
the same prominence.

## What has to be beaten

Scores of the ten development tools from the earlier models, computed again from their sealed forecasts
([earlier-models.json](../results/earlier-models.json)). Remaining life, mean over tools:

| Model | Mean absolute error, s |
|---|---:|
| Elapsed time only | 641 |
| Exposure only | 633 |
| WP09 A1rwWF | 540 |
| Direct regression | 434 |
| Model of step 9 | 364 |

All five answer the same 357 queries. These tools have been used for development since step 7. The numbers are comparable among themselves and are no estimate for a new tool.
