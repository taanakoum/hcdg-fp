# The shared layer `p14_common`

Schema `p14-common/1.0`. Records, chronology, splits, scoring and run bookkeeping for the research extensions. It contains no model, no learned
transform and no encoder, and imports neither track. Dependencies: numpy, scipy, pyarrow, pyyaml; pandas and Pillow only where the older code needs them.

## The six calls

```python
from p14_common.api import visible_prefix, encode_visible, training_targets, predict, seal, score
```

| Call | Gives | Refuses |
|---|---|---|
| `visible_prefix(events, parents, cutoff, intervention, registry)` | everything a forecast at this pass end may use | anything delivered later, a source that is not registered |
| `encode_visible(prefix, fit_transform, encoder_registry)` | features of the active evidence | payloads that are not visible, a modality without an encoder |
| `training_targets(fit_scope, query_ids, label_registry)` | labels of training assets | any query outside the scope |
| `predict(prefix, checkpoint, scenario, rng)` | one `Prediction` | training assets, anything but a prefix, any label read on the way |
| `seal(predictions, run_manifest, destination)` | a frozen folder with digests | replacing an earlier seal |
| `score(seal_path, allowed_outcome_store, protocol)` | scores per query, asset and overall | unsealed or changed predictions, missing forecasts |

Encoders, transforms, predictors and scorers are injected by the tracks.

## Rules that hold everywhere

- **Cutoff.** A forecast is made at a pass end. What is delivered with that pass end counts. The inspection that follows does not, although it is dated at the
  same exposure. `release_order` is an order, not a time.
- **States of a source:** structurally absent, never acquired, acquired but withheld, delivered but unusable, delivered, consumed.
- **One recording counts once:** raw recording, then numeric proxy, then generated clause. A clause may speak when its recording did not arrive, but not when it
  was never made. A second delivery of the same payload is ignored.
- **Hiding a recording** (`Intervention.never`) removes everything derived from it, compared with it or conditional on it.
- **Late and replaced evidence** is dated at its origin. Forecasts already issued stay as they are (`ForecastLog`).
- **Roots** follow content links only. The older event table also counts the photos of the first passes, which a clause merely compares with; here they
  are references.
- **Units** are converted by `convert` or refused. MATWI's exposure (million sensor samples) and pass counts have no conversion to seconds.
- **Labels** are read through a `FitScope`. Inside `predict` every label reader of this layer raises, including the historical scorer.
- **Failed forecasts** make the average of their asset `None`. `mean_of_succeeded` stands beside it and is never quoted alone.
- **Unsupported quantities** are `null` with a reason code, never zero.
- **Averages:** queries within a seed, seeds within an asset, then assets. Improvement is control minus candidate; 10,000 bootstrap draws over assets.

## Future wear

A forecast stores latent wear changes on a fixed grid of cutting time (`grid`, `change`) and draws of the reading error (`noise`). The gaps that were really
observed are targets, so the forecast does not get them; the scorer reads each path off at those gaps.

## Commands

```bash
python -B -m p14_common.cli audit --config configs/research/common/audit.yaml --out "$P14_STATE/manifests"
python -B -m p14_common.cli validate --manifest "$P14_STATE/manifests/manifest.json"
python -B -m p14_common.cli protect --config configs/research/common/audit.yaml --against "$P14_STATE/manifests/protected-before.json"
python -B -m p14_common.cli boundary --allow p14_common/ configs/research/common/
python -B -m p14_common.cli fixture
python -B -m pytest -q --import-mode=importlib tests/research/common
```

PowerShell: the same commands, with `$env:P14_STATE` for the folder.

| Variable | Meaning | Default |
|---|---|---|
| `P14_STATE` | folder for manifests, caches and runs, outside the repository | none |
| `HCDG_RAW` | raw Nonastreda files | `D:/Project14/data/raw/nonastreda` |
| `P14_EXTRACTED` | extracted MATWI and NASA files | `D:/Project14/data/extracted` |
| `P14_COMMON_CACHE` | features of step 13 | `D:/Project14/hcdg-fp/data/common` |

## Fixture

`p14_common/synthetic.py` makes two cohorts of synthetic tools. **They are test data, not evidence.** In `positive`, tools wear at different speeds and the force
signal shows the speed; in `null`, all wear at the same speed. The reference forecast in `testing.py` must gain from the signal in the first and not in the
second. `fixture.json` holds the digests and scores that every machine must reproduce.

## Findings about the data

- **MATWI photos without a recording were given wrong pass numbers.** Recordings and photos have separate counters. The earlier code takes the photo's
  counter where a photo has no recording (103 photos, 72 of them in set 17, which steps 11 to 15 leave out). 66 pass numbers then occur twice, and 94 of
  the 103 photos (22 outside set 17) belong to another pass by their capture time. The adapter here places them by capture time. Results of steps 11 to 15 are not changed;
  how much they depend on this has not been measured.
- **Clause digests in `events.parquet` are digests of the recipe**, not of the sentence. Compare texts, not digests, to find repeated sentences.
- 134 of 512 Nonastreda pass durations are copied from a neighbouring recording (`clock_quality`).
- MATWI has capture times but no delivery times. NASA has neither photos nor wall-clock times.
