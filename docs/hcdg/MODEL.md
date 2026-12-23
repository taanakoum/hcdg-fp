# The final model: how it works, what it achieves, how it relates to the plan

HCDG-FP forecasts how long a milling tool can still cut before its flank wear reaches 110 µm. It gives a new forecast after every
pass, with a probability for every possible time. This document describes the one final model: the configuration frozen in
[wp10_hcdg.json](../../configs/wp10_hcdg.json) and tested once in step 10. Later steps did not change it.

| | |
|---|---|
| **Result on ten unseen tools** | 352 s mean error, against 503 s for WP09's A1rwWF and 701 s for elapsed life |
| **How sure is that** | 150 s better than A1rwWF, 95% interval from 318 s better to 6 s worse, better on 8 of 10 tools |
| **Main weakness** | T10, the tool that lasted longest: 1,046 s error, and its 90% interval covers only 16% of the queries |
| **Surprise of the last check** | Its central idea, a speed of wear for each tool, improves wear forecasts far ahead, but not the average error of remaining life |
| **Conforms to the handbook** | Yes for the core design. One structural departure, several smaller ones and the open points are listed [below](#conformity-with-the-plan) |

## The idea in one paragraph

The model keeps a table of probabilities over two unknown numbers of a tool: **how worn it is** and **how fast it wears**. Cutting time
moves the table forward. Photos of chips and workpiece correct the wear. Force says how long this tool will last in total. From the
table, the model computes the probability that the limit is not reached after any further cutting time.

```mermaid
flowchart LR
  T[Nine training tools] --> P[Starting belief:<br/>wear at the start, speed of wear]
  P --> B[(Belief over<br/>wear and speed)]
  C[Cutting time of a pass] -->|moves it forward| B
  V[Chip and workpiece photos,<br/>tool photo in some folds] -->|ridge head, calibrated| L{Ledger: each<br/>recording counts once}
  X[Log text] -->|only if its photo is lost| L
  L -->|dated at its own pass| B
  F[Force] -->|reads total life| J[Weigh every possible<br/>time of failure]
  B --> S[Chance of still being<br/>below 110 µm after h seconds]
  S --> J
  J --> O[Remaining life, intervals, risk,<br/>wear and speed, warnings]
```

## Step by step

**1. Wear only grows, at a speed that belongs to the tool.** Each tool has its own speed $r$, drawn from the spread seen in the training
tools. Wear at the start is at least zero. During a pass, wear grows by a random amount that cannot be negative:

$$
\log r \sim N(\mu, \sigma^2), \qquad \Delta W \sim \mathrm{Gamma}\!\left(\frac{\Delta a}{\kappa},\ \kappa r\right), \qquad a = s^{c}
$$

$s$ is cutting time in 1,000 s. With $c > 1$, wear speeds up with use. Each fold chose $c$ (1, 1.25 or 1.5) on its own training tools.
The spread $\kappa$ and the noise of the wear grades (6 to 8 µm) are those that explain the training tools' raw grades best.

**2. Photos become a wear reading.** A ridge regression turns seven numbers measured on the chip and workpiece photos into micrometres.
Six of the ten folds add the chip photo itself (DINOv2, 8 components), and six use the tool photo (16 components) as a second reading. The
regression also learns from differences between passes of the same cutting position, which cancels constant offsets. It never sees
cutting time or tool names, because a head could otherwise just read the clock.

**3. Each reading gets an honest error.** Readings of training tools that the head had not seen show how wrong it is: about 15 µm for a
single photo, plus an error of about 5 µm that stays with the tool. Errors also repeat from pass to pass, so ten readings are not worth ten
independent ones. Each counts for about half. Readings whose inputs lie outside the range of the training tools are ignored.

**4. Every recording counts once, at the time it describes.** A photo of pass 12 arrives after the forecast of pass 12. It then corrects
the belief *at pass 12*, and everything after that is recomputed. Log text is written from the sensors, so it only counts when
its photo is lost. A copy never makes the model more certain.

**5. Force speaks about total life.** A second ridge regression reads remaining life from 36 force descriptors, cutting time and its
square. Within one tool those readings all say the same thing: its total life $T$. They are averaged into one measurement of $T$, with an
error learned from training tools. Every possible time of failure is then weighted by how well it fits:

$$
P(\text{failure at } t \mid \text{all}) \propto P(\text{failure at } t \mid \text{time, photos}) \cdot L_{\text{force}}(t)
$$

Because $L$ only depends on when the limit is reached, the same rule gives the belief about wear and speed. All outputs therefore come from
one joint distribution.

**6. From belief to remaining life.** For given wear $w$ and speed $r$, the chance of still being below the limit $b$ after $h$ more seconds
has a closed form. The model averages it over the table:

$$
S(h) = \sum_{w<b,\ r} p(w, r)\; P\!\left(\frac{a(s+h)-a(s)}{\kappa},\ \frac{b-w}{\kappa r}\right)
$$

$P$ is the regularised lower incomplete gamma function. The mean, median and intervals and the risk within 300 and 600 s are all read
from this one curve.

## One forecast, taken apart

`python -B -m scripts.forecast T3 --pass 20` prints this. T3 was not among the training tools, and its labels are hidden from the process.

```text
nonastreda/T3R5B4: 20 passes, 1916 s of cutting. Model of fold 2, trained on the other 9 tools.
Remaining life to 110 um: 748 s (90% interval 0 to 1817 s, median 645 s)
Limit reached within 300 s: 23%; within 600 s: 47%; already reached: 5%
Wear now 81 um (56 to 111); speed 38 um per 1,000 s (20 to 62)
Built up from: cutting time only 1922 s (0 to 4524); with photos 1722 s (259 to 3833); with photos and force 748 s (0 to 1817)
Readings used: 15 x life, 19 x chip+work, differences x2
Not used: 49 x no observation model reads it, 28 x already counted through chip+work, differences x2
Warnings: force points outside the lives of the training tools
```

Cutting time alone leaves almost everything open. Photos narrow the interval by a fifth. Force moves the forecast by 1,000 s and halves
the interval.

## Results

![Forecasts over the life of each tool](model_forecasts.png)

| Outer tests: 357 queries, ten tools with equal weight | Error (s) | Error in the last 600 s | 90% interval: coverage, width (s) |
|---|---:|---:|---:|
| **Final model** | **352** | **174** | 90%, 1,945 |
| Direct regression on the same data | 441 | 390 | 88%, 1,858 |
| A1rwWF (WP09) | 503 | 330 | 94%, 2,505 |
| A1rwWF+M3 (WP09) | 520 | 298 | 93%, 2,544 |
| Without force | 562 | 153 | 100%, 3,384 |
| Cutting time only | 664 | 540 | 100%, 4,057 |
| Elapsed life | 701 | 493 | - |

Source: [step-10-outer.json](results/step-10-outer.json). These tests were scored once. The [release package](release/README.md) has the
details, including alarms, other wear limits and lost data.

**What each modality does**

| Modality | Role in the final model | Effect on the outer tests |
|---|---|---|
| Force (time series) | One measurement of total life | **Brings the accuracy:** 562 s without it |
| Chip, workpiece and tool photos | Readings of current wear | Narrow the intervals; the error does not change (345 s without them) |
| Text (log written from the sensors) | Stands in for a lost photo | None when everything arrives; not independent evidence |

**Lost, late and corrupted data:** 382 s on average over 27 views, 664 s at worst, when nothing is recorded.

### Where it fails

- **T10 lasted longer than every training tool** (5,312 s; the longest of them 4,522 s). The model expects a life like those it knows and is
  too sure of it.
- **The warnings do not mark bad forecasts.** On inner splits, forecasts with a warning are off by 350 s and those without by 365 s. The
  warnings describe the input; they do not measure trust.
- **On T9 photos and force both pointed to a longer life than it had:** 679 s error, where A1rwWF has 387 s and elapsed life 93 s.
- **The 90% average hides two faults.** Eight tools are covered all the time, so their intervals are too wide. T10 is hardly covered.
- **Why force works is not known.** The link holds between ten tools and passed a permutation test: with the force of other tools the
  best of 200 runs had 477 s of error on inner splits, the real one 388 s. That is no proof of a cause.

### Does each tool need its own speed?

The handbook keeps the individual speed if it forecasts future wear better than one speed for all tools. That was not tested before step 16, on
40 inner splits:

| | Own speed (final model) | One speed for all |
|---|---:|---:|
| Wear 16 passes ahead, photos only: error | 17.6 µm | 19.3 µm |
| Wear 8 passes ahead, photos only: error | 15.8 µm | 16.3 µm |
| Remaining life: error | 371 s | 370 s |
| Remaining life: log score (lower is better) | 3.70 | 3.69 |
| 90% interval covers | 93% | 87% |
| T10, longest life: error, coverage | 947 s, 47% | 1,116 s, 11% |
| T5, shortest life: error, coverage | 458 s, 98% | 595 s, 70% |

**It passes the handbook's test, narrowly.** Far ahead, wear is forecast better: 1.7 µm less error, 95% interval 0.4 to 3.8, and half of that
comes from T10. **Remaining life does not gain on average.** The individual speed is better there on the four tools with the most extreme
lives and worse on the six in between. The project's own selection rule looks at remaining life and would have taken the simpler
version. The model stays as sealed, because the ten tools cannot judge a change any more. New tools should test both versions.

### What it assumes

- Wear never goes back, and one tool keeps one speed. Cutting continues under the same conditions; Nonastreda has only one setting.
- A new tool resembles the training tools. This is what T10 breaks.
- The limit is the registered one: the smoothed average wear of the four cutting positions reaches 110 µm. A single edge can get there earlier.
- Errors of photos and force are independent of each other.

### Further comparisons (step 16, inner splits)

The handbook asks for comparisons that had never been run. They use inner splits only, with rules fixed beforehand (D-127 to D-133), and
none of them may change the model.

| Comparison | Final model | Alternative |
|---|---:|---:|
| Discrete hazard on the same data | 367 s | 505 s |
| Every reading independent, no shared error ("naive product") | 367 s, 91% covered | 573 s, 40% covered |
| Kaplan-Meier | 367 s | 701 s |
| Straight line through the photo readings, with shrinkage; without | 367 s | 1,701 s; 3,057 s |
| Photos 3 passes late, dated when they arrive instead of when they were taken | 383 s | 413 s |
| Photos 5 passes late, the same | 393 s | 464 s |

The last two rows are from 40 splits and not certain with force (5 passes: 71 s less error, 95% interval 17 s more to 146 s less).
Without force the gain is clear: 248 s. The log score slightly prefers the wrong date, because it lengthens the forecasts of T10.

## What was tried and left out

| Idea | Outcome | Where |
|---|---|---|
| Neural heads on the same inputs, token adapters | Worse than ridge: about 350 rows from 8 tools are too few | [step 9](progress/step-09.md) |
| Causal discovery to choose the inputs | No method was reliable at this sample size in simulation | [step 9](progress/step-09.md), [14](progress/step-14.md) |
| Several datasets in one hierarchical model | Less error on two of three datasets with measured wear; the gate was not passed | [step 11](progress/step-11.md) |
| Repair of the false certainty; force in the speed of wear | Did not reach its coverage gate | [step 12](progress/step-12.md) |
| Three modalities shared between datasets | Reads wear in MATWI; no gain for life | [step 13](progress/step-13.md), [15](progress/step-15.md) |
| Synthetic tools | No gain; a deliberately broken generator did as well | [step 15](progress/step-15.md) |

For **MATWI** there is a separate wear reader that measures the wear band in the photo (step 15). It is not part of this model.

## Conformity with the plan

**The core conforms.** Hidden wear and speed, growth that never reverses, calibrated readings, one count per recording, correct dating of
late data, first-passage survival, sealed outer tests: all are built as the handbook describes and covered by tests. The full table, section
by section, is in [COMPLIANCE.md](COMPLIANCE.md#final-review-the-final-model-against-the-handbook).

**Where the model departs from the handbook**

| Handbook | Final model | Why |
|---|---|---|
| Force is a wear reading inside the filter (I.4, 3.3) | Force measures total life | It says little about current wear. As evidence on life it lowers the error from 562 to 352 s |
| No sensor head sees cutting time at first (I.4) | The force regression does; the photo heads do not | It predicts remaining life. A permutation test shows that force adds more than the clock |
| Individual speed tested against one fleet speed before it is kept (I.4, I.9) | Tested only in step 16: better for wear far ahead, equal for remaining life | Missed earlier; the outer tests were spent by then |
| Student-t or Gaussian errors by held-out score (I.4) | Student-t, although a Gaussian fits single readings slightly better | Also found in step 16 |
| Huber loss on differences, gradient training (10) | Squared loss, solved exactly | Ridge needs no training schedule or seeds |
| Inner folds 7/1/1 (12) | Leave one of nine out | Owner's decision (D-005) |

**What is still open**

- The strongest WP09 model, A1rwW+M3, cannot be paired: its forecasts are on the cluster.
- GRU-D and the wear-bin CT-HMM were not run, nor were the neural variants I.7 B to H. They are untested, not refuted.
- The meaning of B (probably one of four cutting edges) has no source that confirms it.
- **All ten tools are used up.** Only new tools can confirm the result (gate G7); the plan for such a test is not written yet. Transfer to other datasets (G6) and discovery (G5) did not pass.

## Use it

```bash
.venv/Scripts/python.exe -B -m scripts.forecast T3 --pass 20      # one forecast in words
.venv/Scripts/python.exe -B -m scripts.forecast T3 --out T3.json  # every forecast of the tool as a full record
.venv/Scripts/python.exe -B -m scripts.forecast --check           # rebuilds all ten tools and compares with the seal
```

The last command rebuilt all 512 forecasts with today's code. They equal the sealed ones
([step-16-reproduced.json](results/step-16-reproduced.json)). A record holds everything section 8 of the handbook asks for: state with
covariance, remaining life, risks, the recordings used and refused with the reason, warnings, numerical checks and computing time.

| Where | What |
|---|---|
| [dynamics.py](../../wp10_hcdg/dynamics.py), [numerics.py](../../wp10_hcdg/numerics.py) | Growth of wear, starting belief, grid |
| [features.py](../../wp10_hcdg/features.py), [heads.py](../../wp10_hcdg/heads.py), [calibration.py](../../wp10_hcdg/calibration.py) | From photos, force and text to calibrated readings |
| [lineage.py](../../wp10_hcdg/lineage.py), [filter.py](../../wp10_hcdg/filter.py) | Which recording counts, and when; the belief |
| [survival.py](../../wp10_hcdg/survival.py), [record.py](../../wp10_hcdg/record.py) | Remaining life and the full record |
| [train.py](../../wp10_hcdg/train.py) | Fitting, and the forecast event by event |
