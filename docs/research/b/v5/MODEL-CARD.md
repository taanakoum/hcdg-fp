# Model card of B V5

**State on 27 December 2026: no model is released.** No V5 network was trained on recordings of a machine. The checkpoints that exist come from tiny synthetic runs and must not be used. This card says what a trained model would be, and for what.

## Purpose

Forecasts for one tool or bearing from the recordings that have arrived so far: wear, remaining life, known kinds of damage and fault, each as a distribution. Beside each forecast: what every fresh source is expected to be worth for this task and horizon, also as a distribution, and how the forecast changes without it.

## Input and output

| | |
|---|---|
| Input | Signals in windows of 512 samples, photos of 224 x 224, clauses derived from recordings; for each recording its age, release time, exposure, quality and working conditions. Never the name of the asset, the pass number or the length of its life |
| Output | Wear as a mixture of Student laws, lifetime as survival over time, damage and fault as probabilities; for each of the three groups of sources a law of the gain in nats, its chance to be negative, and its interactions |
| No answer | A task without labels on a data set gets a reason instead of a number. Without any recording there is a forecast from the clock only, and faults are not named |

## Size

Parameters without the pretrained encoders, with heads for all real tasks:

| Arm | Width, blocks | Millions |
|---|---|---|
| `v4` (intermediate control) | 256, 6 | 14.5 |
| `v5` and `v5-free` (its deciding control) | 384, 8 | 43.5 |
| `v5-plain` (ordinary attention) | 384, 8 | 26.5 |
| `v5-dense` (ordinary attention, matched size) | 384, 17 | 42.5 |
| `v5-large` | 512, 12 | 109.5 |
| `v5-latent` (stochastic evidence) | 384, 8 | 44.4 |
| `v5-nograph` | 384, 8 | 35.3 |
| `v5-cde` (neural differential equation as history) | 384 | 30.5 |

Pretrained encoders: Mantis-8M (MIT), DINOv2-small and Qwen3-Embedding-0.6B (Apache-2.0), at the revisions and digests in `configs/research/b/encoder_registry.yaml`. They are frozen, except in the three arms `v5-native-…`.

## Training

Pretext tasks without labels; then the tasks; then the laws of the gain, taught by networks that never saw the asset; then the mixture of experts; then the domain code; then everything together at small rates. All fits, scales and choices use training assets only, 10 folds by asset, seeds 17, 43 and 101.

**Data.** Nonastreda (10 tools), MATWI (17 sets), NASA milling (15 tools), CWRU (10 bearings), XJTU-SY (15 bearings): 67 assets. All of it is development data, and the Nonastreda tools were inspected many times before.

## Do not use it

- to stop a machine or to release a part;
- to name the cause of a fault: a record says what this model does without a recording, not why something fails;
- for the onset of a fault: no data set here has an independent annotation;
- on another machine, sensor or material without the transfer protocol and a few labelled assets of it.

## Known weaknesses

- 67 assets are few for 43 million parameters. The control of equal size without gain labels shows whether the size or the labels matter; a smaller network that is as good is the better one.
- A gain is a gain for this forecaster. A negative one means that the model uses the source badly, not that the sensor is harmful.
- Remaining life exists on Nonastreda only and means the crossing of 110 um, read afterwards.
- The clauses are derived from the sensors and add no independent information.
- Between data sets the domain code has five examples to learn from. A claim about new domains needs the transfer campaign.
