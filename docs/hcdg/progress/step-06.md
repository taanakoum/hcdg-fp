# Step 6: forecasts without sensors

**Built:** exposure-only model, forecasts from past inspections, and WP09's inspection model called unchanged. Fitting,
selection and forecasting code is in `wp10_hcdg/train.py` and `wp10_hcdg/filter.py`.

**Results**, all 90 inner splits, equal weight per tool, from `results/step-06-no-sensor.json`:

| Model | MAE of mean (s) | MAE of median (s) | Bias (s) | 90% coverage | Width (s) | Log score |
|---|---:|---:|---:|---:|---:|---:|
| Elapsed life | 707 | 707 | +44 | – | – | – |
| Exposure-only | 709 | 714 | +219 | 88.9% | 3,689 | 4.314 |
| WP09 inspection model | – | 686 | +276 | – | – | – |
| **Past inspections, this process** | 420 | 430 | +2 | 93.1% | 2,738 | 3.830 |

- Exposure-only is no better than elapsed life in error, as expected; it adds a distribution.
- Past measured wear cuts the error by 41%. This is a different information setting, not a label-free result. It shows
  the process model can use wear evidence when it is good.
- Clocks chosen: c = 1.5 in 5 folds, c = 2 in 4, c = 1.25 in 1 (exposure-only). All folds chose all passes over
  passes before the limit.

**Open:** with c = 2 the dispersion still reaches the largest candidate, 1.6. With c = 1.5 it does not.

**Tests:** a fully masked run equals exposure-only exactly; a grade never changes a forecast made before its photo;
renaming a tool changes nothing; only fit tools' tables are read.

**Checked against the plan, task and handbook:** see `COMPLIANCE.md`. The first run used a dispersion range that was
too narrow (D-028); its results are kept.
