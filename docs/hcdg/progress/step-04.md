# Step 4: reference forecasts and scoring

**Built**
- `wp10_hcdg/adapters/baselines.py`: stored WP09 forecasts mapped to our queries. Outer ones are locked until step 10.
- `wp10_hcdg/eval.py`: equal-tool scoring that calls WP09's own metric code, plus the predeclared 60 s log score.
- `docs/hcdg/TASK.md` (the original task, word for word) and `docs/hcdg/COMPLIANCE.md`.

**Results**, inner validation tools, 40 registered fold-tool pairs, from `results/step-04-baselines.json`:

| Model | MAE (s) | Bias (s) | 90% coverage | Width (s) | Interval score (s) |
|---|---:|---:|---:|---:|---:|
| A1rwWF | 526 | +16 | 94.8% | 3,773 | 3,938 |
| A1rwWF, recalibrated | 526 | +16 | 90.8% | 3,032 | 3,349 |
| A1rwWF+M3, recalibrated | 525 | -11 | 90.6% | 3,065 | 3,442 |
| Elapsed life | 708 | +45 | – | – | – |
| Constant | 985 | 0 | – | – | – |

- The published inner MAE of both stored models is reproduced exactly (526.03 and 525.33 s).
- A1rwWF minus elapsed life: -182 s, 95% interval -379 to +11, better on 6 of 10 tools.
- Elapsed life is 708 s here against 748 s in the WP09 report, because ours uses all 8 allowed tools and theirs the 7
  fit tools.

**Excluded:** 155 pass ends at or after the endpoint. 50 of the 90 inner splits have no stored WP09 forecast.

**Checked against the plan, task and handbook:** see `COMPLIANCE.md`. The one unmet item is the A1rwW+M3 comparator.
