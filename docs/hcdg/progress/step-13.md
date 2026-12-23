# Step 13: three modalities, one pipeline, three datasets

The owner asked for time series, vision and text for every dataset, after a review of steps 0 to 12 against the whole handbook (`COMPLIANCE.md`,
D-100). Designs and gates were committed before scoring (D-101 to D-108, D-114). No outer forecast was touched.

**Result**
- **The pipeline carries over.** The same encoders, features and rules run on all three datasets, and with eight labelled tools the sensors read
  wear better than the clock in all three (second round).
- **The learned weights do not carry over.** Using what other machines taught makes wear reading worse, not better, with 1, 2 and 4 labelled
  tools. A new dataset needs a few labelled tools of its own.
- **Life forecasts gain only in Nonastreda** (17% and 10% less error with 2 and 4 reference tools). The gate for all datasets is not passed.

## 1. What each dataset offers

| | Nonastreda | MATWI | NASA milling |
|---|---|---|---|
| Time series | 3-axis force | 3-axis force, vibration, sound | spindle current, vibration, acoustic emission |
| Vision | tool, chip and workpiece photo | insert photo | **none exists; masked** |
| Text | settings, log of the sensors, chip and workpiece sentences | settings, log of the sensors | settings, log of the sensors |
| Tools, graded passes after the first ones | 10; 472 scored passes | 16; 1,292 | 15; 123 |

- NASA therefore has two modalities. No photo was made up for it: the handbook forbids invented images.
- All text is written from the sensors and the settings. Only the settings are new information. Sentences about a sensor are copies of it and
  count only when that sensor is lost.

## 2. One description for all (D-102, D-106, D-107)

- **Time series:** the cutting seconds of a pass, found from the signal; four roles (load, thrust, vibration, sound); strength, four frequency
  bands in hertz, kurtosis, shape. Different sampling rates give the same figures (tested). Dead, clipped and corrupt channels are masked.
- **Photos:** DINOv2-S, one version, one crop size, edge on top in every dataset (Nonastreda is flipped).
- **Text:** WP09's wording, frozen Qwen3 embedding, figures parsed back. No clock, no wear.
- **Force tokens:** Mantis, 1 kHz, below 400 Hz. The handbook asked for them; steps 5 to 12 had left them out.

Checks changed the masks twice before any score: a rule for "dead" channels had removed 67 good Nonastreda recordings, and NASA's DC current
sits at its ceiling late in half of the cases, so the AC current is used.

## 3. Reading wear

Mean absolute error of log wear on a tool that was never used, equal weight per tool. 0.20 means about 20% off.
*Own*: labelled tools of the same dataset only. *Shared*: other datasets give common weights, the labelled tools correct them.

| | Nonastreda, 2 / 4 / 8 tools | MATWI | NASA |
|---|---|---|---|
| Constant | 0.401 / 0.395 / 0.394 | 0.637 / 0.627 / 0.617 | 0.487 / 0.483 / 0.478 |
| Clock only | 0.259 / 0.223 / 0.229 | 0.688 / 0.650 / 0.636 | 0.656 / 0.500 / 0.453 |
| Round 1, own: time series | 0.434 / 0.375 / 0.373 | 0.714 / 0.709 / 0.663 | 0.508 / 0.464 / 0.432 |
| Round 1, own: photos | 0.254 / 0.231 / 0.221 | 0.700 / 0.624 / 0.588 | no photos |
| Round 1, own: both | 0.276 / 0.235 / 0.212 | 0.686 / 0.676 / 0.607 | 0.508 / 0.464 / 0.432 |
| Round 1, shared: both | 0.414 / 0.258 / 0.212 | 0.754 / 0.720 / 0.698 | 0.525 / 0.484 / 0.445 |
| **Round 2, own: both with absolute look** | **0.245 / 0.204 / 0.201** | 0.699 / 0.655 / **0.557** | **0.422 / 0.377 / 0.372** |
| Round 2, pooled | 0.346 / 0.326 / 0.282 | 0.733 / 0.639 / 0.643 | 0.563 / 0.485 / 0.405 |
| Round 2, shared | 0.554 / 0.386 / 0.320 | 0.875 / 0.692 / 0.612 | 0.501 / 0.458 / 0.413 |
| Round 2, guarded | 0.245 / 0.204 / 0.201 | 0.715 / 0.675 / 0.577 | 0.462 / 0.413 / 0.369 |
| No labelled tool (round 2) | 0.757 | 0.983 | 1.450 |

| Gate (D-104) | Round 1 | Round 2 |
|---|---|---|
| H3a: sensors beat the clock by 5%, 8 tools | Nonastreda yes (0.93), MATWI no (0.96) | yes: 0.88 [0.69, 1.17], 7 of 10 tools; 0.88 [0.74, 1.03], 10 of 16. NASA 0.82 [0.62, 1.06], 10 of 15 |
| H3b: borrowing beats own labels by 5%, 2 and 4 tools | no in both directions | no in both directions |

- **Why round one failed on MATWI:** 0.54 of the error of 0.61 was the wear level of the whole tool. Changes since the first passes cannot show
  how worn a tool already is, and MATWI tools start between 15 and 120 um. The absolute look of a tool, used within its dataset only, repairs
  part of this.
- **All intervals of H3a include no gain.** The pass in round two came after a first look at the same tools, so it is a lead, not a confirmation.
- **In Nonastreda much of the apparent skill is the clock.** Fed with another tool's evidence at the same pass, the reader still reaches 0.227
  against 0.201, because these tools wear alike.
- **MATWI remains hard:** 0.557 means readings that are typically off by a factor of 1.7.
- **Why the weights do not transfer:** the edge fills the picture differently, load means force in one machine and current in another, and in
  MATWI chips sticking to the edge change the photo as much as wear does. With no labelled tool the reader is worse than a constant everywhere.
- The guard keeps the harm small (at most 3% in MATWI, 10% in NASA, none in Nonastreda) but finds almost nothing to gain.

## 4. Forecasting life from the sensors (H3c)

Step 11's wear model with 2 or 4 reference tools; the new tool's measured wear is replaced by the sensor reading and its error law. Error of the
median forecast as a share of the tool's life, equal weight per tool.

| | Nonastreda, 2 / 4 reference tools | MATWI | NASA |
|---|---|---|---|
| No evidence: settings and clock | 0.217 / 0.240 | 0.896 / 0.895 | 0.341 / 0.227 |
| Round 1, own | 0.218 / 0.214 | 0.939 / 0.896 | 0.367 / 0.236 |
| Round 1, shared | 0.231 / 0.242 | 0.937 / 0.861 | 0.353 / 0.243 |
| **Round 2, own** | 0.180 / 0.215 | 0.875 / 0.898 | 0.373 / 0.233 |
| **Round 2, guarded** | 0.180 / 0.215 | 0.875 / 0.894 | 0.378 / 0.240 |
| Round 2, another tool's readings | 0.242 / 0.254 | 0.914 / 0.917 | 0.431 / 0.267 |
| Measured wear (ceiling) | 0.126 / 0.126 | 0.622 / 0.575 | 0.295 / 0.220 |
| Ratio, round 2 guarded against no evidence | 0.83 [0.71, 1.00] / 0.90 [0.76, 1.03] | 0.98 [0.92, 1.18] / 1.00 [0.97, 1.09] | 1.11 [1.01, 1.24] / 1.06 [0.89, 1.26] |
| Coverage of 90% intervals, round 2 guarded | 99%, worst 92% / 89%, worst 30% | 67%, worst 0% / 70%, worst 0% | 95%, worst 75% / 98%, worst 81% |
| Coverage without evidence | 100%, worst 100% / 92%, worst 50% | 66%, worst 0% / 69%, worst 0% | 95%, worst 75% / 100%, worst 100% |

**Gate H3c is not passed.**
- **Nonastreda gains:** 17% and 10% less error than without sensors, and clearly less than with another tool's readings (0.74 and 0.85). With four
  reference tools T5 is covered in only 30% of its forecasts; the bar is 50%. Without sensors it is covered in 50%.
- **MATWI gains nothing.** Even measured wear leaves an error of about 0.6 of the life, and set 5, the shortest-lived
  tool with three readings, is never covered: its life is always forecast far too long.
- **NASA loses** 11% and 6%. Its readings before the limit are few (three to eleven per tool) and measured wear itself helps little there.
- **Reason found afterwards (D-117):** how far a reading can be trusted is learned from all datasets together. That is wrong in both directions:

| Persistent error per tool, log units, 4 labelled tools | Assumed | Actual |
|---|---:|---:|
| Nonastreda | 0.52 | 0.13 |
| MATWI | 0.44 | 0.76 |
| NASA | 0.30 | 0.36 |

Good readings are half ignored in Nonastreda, poor ones trusted too much in MATWI. The repair, an error law of the dataset's own, was **not** scored:
these tools have been used twice, and the diagnosis used their wear.

## 5. Text

Inputs of round one, own labels. "Text" is what is left when all sensors and photos of a tool are lost but its log is kept.

| | Nonastreda, 2 / 4 / 8 tools | MATWI | NASA |
|---|---|---|---|
| Text alone | 0.313 / 0.299 / 0.265 | 0.667 / 0.630 / 0.602 | 0.524 / 0.484 / 0.416 |
| Sensors and photos | 0.276 / 0.235 / 0.212 | 0.686 / 0.676 / 0.607 | 0.508 / 0.464 / 0.432 |
| Both | 0.264 / 0.222 / 0.209 | 0.637 / 0.662 / 0.618 | 0.506 / 0.481 / 0.450 |
| Ratio, with text against without | 0.96 / 0.94 / 0.99 | 0.93 / 0.98 / 1.02 | 1.00 / 1.04 / 1.04 |

- **With two labelled tools text helps a little** in Nonastreda and MATWI (4% to 7%), with eight it does not. It repeats the sensors in a simpler
  form, which is worth something only while there are too few tools to learn from the sensors directly.
- **As a fallback it works:** alone it beats a constant with eight tools in all three datasets, though not the clock in Nonastreda (0.229).
- By the rule of D-101 text is not counted next to its own sources in the forecasts.

## 6. Force tokens

Own labels, time series only, inputs of round one.

| | Nonastreda, 2 / 4 / 8 tools | MATWI |
|---|---|---|
| Descriptors | 0.434 / 0.375 / 0.373 | 0.714 / 0.709 / 0.663 |
| Descriptors and Mantis tokens | 0.391 / 0.379 / 0.348 | 0.677 / 0.696 / 0.644 |
| Ratio | 0.90 [0.86, 0.94] / 1.01 [0.94, 1.13] / 0.93 [0.83, 1.02] | 0.95 [0.84, 1.07] / 0.98 [0.91, 1.07] / 0.97 [0.92, 1.03] |

- The tokens help a little in five of six cases; only one interval excludes no gain (Nonastreda, two tools).
- With eight labelled tools, force and vibration without photos stay behind the clock in both datasets (0.229 and 0.636), with or without tokens. The photos and the absolute look carry round two.
- They were not added to round two: it was fixed before MATWI's tokens existed, and it was the last one.

## 7. What this means for a new dataset

1. Run `scripts/extract_common.py` on it: same encoders, same figures, no training.
2. Grade the wear of a few of its tools; eight gave a gain over the clock in all three datasets, two did not in MATWI.
3. Fit the small ridge on those tools only. Take from the other datasets the shape of the wear process, not the reading weights.

## 8. Limits

- The tools of round two had been seen in round one. No figure here is a confirmation on new tools.
- The limit for MATWI's life is 150 um as in step 11; the handbook names 200 um, which fewer tools reach (8 of 17 tools against 11).
- NASA has no photos, so "three modalities" is tested on two datasets.
- Text holds no information of its own except the settings. Real operator notes would be needed to test text as a source.
- Not run: training the encoders themselves on several machines (I.7 B to H). With 41 tools in total it would probably fit the machines rather than the wear; this is untested.

## Checks

- Full test suite on this branch: 293 tests pass. New: `test_step13_signals.py`, `test_step13_extraction.py`, `test_step13_sensors.py`,
  `test_step13_life.py`, `test_step14_causes.py`.
- With measured wear in place of sensor readings, the life forecast equals step 11's. Rows computed twice (rounds, text part) agree exactly.
- The sealed forecasts, the frozen configuration and the submodule are unchanged. The suite found two slips, both repaired: an edited lock file whose
  hash is part of the release, and the discovery code imported by a script that makes forecasts.
