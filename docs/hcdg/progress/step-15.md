# Step 15: which dataset suits the approach, measured wear for MATWI, synthetic tools for Nonastreda

The owner asked three things: go on with the dataset that suits the present approach; derive a new approach for the other one, with the aim of
generalising; and find out whether synthetic data can repair the shortage of tools in Nonastreda and be defended in a paper. All three
modalities had to take part. Designs and gates were committed before scoring (D-119 to D-124). No outer forecast was opened.

**Answers**
- **The present approach suits Nonastreda.** There the sensors now improve the life forecast with 2, 4 and 8 reference tools (9%, 13% and 20%
  less error). The full gate is still missed.
- **MATWI needed another way to read photos: measure the worn band instead of guessing wear from an image vector.** On eleven sets that nobody
  had looked at, this has 22% less error than the reader of step 13. Gate M passed.
- **It generalises to new tools and settings, not to another microscope.** Moved to Nonastreda with only its scale fitted again, it is 48% to 60%
  worse than learning from the same one or two tools. Gate M2 missed.
- **Reading wear better did not make life forecasts in MATWI better.** The average gain comes from one set. Gate L missed.
- **Synthetic tools do not help Nonastreda.** They can be made and tested in a way that is defensible, and that test says no: a generator that
  is broken on purpose does as well.

## 1. Which dataset (D-119)

| | Nonastreda | MATWI |
|---|---|---|
| Ends of life known | 10 of 10 tools | 9 of the 14 sets with a full record |
| Wear grades | measured after every pass | one grade per photo, often in steps of 25 or 50 um |
| Operating settings | one for all tools | vary between tools |
| Life error, step 11's model with measured wear | 0.126 of a life | - |
| Life error, frozen HCDG-FP on inner splits | **0.10 of a life** | not built for it |
| Reading wear from sensors, step 13, 8 tools | off by about 20% | off by a factor of 1.7 |

## 2. Nonastreda: how much to trust a reading (D-120, gate N)

The error law of step 13 learned mostly from other datasets how wrong a reading is. Now every labelled tool of the dataset itself weighs one and
all foreign tools together weigh two. The reader is one ridge on time series, photos and text.

| Life error, share of a life | 2 tools | 4 tools | 8 tools |
|---|---:|---:|---:|
| No sensors | 0.217 | 0.240 | 0.212 |
| All three modalities, old error law | 0.195 | 0.214 | 0.201 |
| **All three modalities, new error law** | **0.197** | **0.209** | **0.170** |
| Ratio to no sensors | 0.91 [0.77, 1.10] | 0.87 [0.79, 0.95] | 0.80 [0.73, 0.89] |
| Tools improved | 6 of 10 | 7 of 10 | 8 of 10 |

- With 8 tools the new law has 16% less error than the old one, on all ten tools.
- **Gate N is missed** for two reasons: with 4 reference tools T5 is covered 49% of the time (50% was asked), and in MATWI with 2 tools the same
  reader makes the forecast 13% worse.
- **The weight of two is not decisive.** With weights one, two and four the error is 0.199, 0.197, 0.195 (2 tools), 0.206, 0.209, 0.211 (4) and
  0.163, 0.170, 0.178 (8). Weight one would have met the coverage rule for T5. It was not chosen, because that is only known after scoring.
- **Found afterwards, exploratory:** reading life directly from the three modalities, without a wear model, has an error of 0.224, 0.214 and
  0.142. With 8 tools that is a third less than no sensors (0.67 [0.51, 0.79], 9 of 10 tools) and 17% less than the wear model with sensors
  (0.83 [0.61, 1.04], not certain). With 2 tools it is 14% worse. The wear model is worth most when tools are few.

## 3. MATWI: measuring the band (D-121, D-123, gate M)

1. The cutting edge is found as a straight line. DINOv2-S tokens (about 24 um each) describe the metal around it.
2. **Measured, no wear label:** a token is worn if it does not look like the same tool's own unworn flank in its first five photos. What is worn
   without a gap from the edge down is the band.
3. **Learned from grades:** a small layer that says for each token how likely it is worn.
4. Both give a height in tokens; one or two numbers per camera turn it into um. The photo reading is their mean, and wear may only grow.
5. Time series, text and the older photo features then correct this reading in a ridge.

Mean absolute error of log wear. Trained on sets 2, 5, 8, 10, 12, 16; the eleven others were scored once.

| Reader | Six design sets, left out in turn | Eleven unseen sets |
|---|---:|---:|
| Constant | 0.786 | 0.499 |
| Step 13 | 0.766 | 0.432 |
| Learned layer only | 0.475 | 0.461 |
| Measured only | 0.587 | 0.345 |
| **Photo: both (frozen)** | **0.433** | **0.337** |
| Photo, corrected by all three modalities | 0.452 | 0.353 |

- **Gate M passed, narrowly:** ratio 0.78 [0.57, 0.99] against step 13 (0.80 was asked), better on 8 of 11 sets.
- The version with all three modalities has 18% less error than step 13. On its own it would have missed the bar by two points.
- **What generalises best is the part without labels.** With two numbers learned from six tools it is almost as good as the full reading.
- Time series and text add nothing to a measured band here (5% worse, not certain). MATWI's text only repeats the settings and the sensors.
- Sets 7, 14 and 15 are still read wrongly by a factor of about 2, by every reader. Set 2 fails for the own-flank reading because its first
  photos are out of focus.

### Transfer to Nonastreda (gate M2)

The layer trained on MATWI and the own-flank height read Nonastreda's photos; one or two labelled Nonastreda tools give only the size of a
token. Error of log wear on the other tools, 220 encoded photos in all:

| Labelled tools | Band from MATWI | *Own* reader, same tools | Constant | Ratio to *own* |
|---|---:|---:|---:|---|
| 1 | 0.415 | 0.280 | 0.431 | 1.48 [1.29, 1.69] |
| 2 | 0.374 | 0.235 | 0.399 | 1.60 [1.34, 1.87] |

- **Missed.** It is hardly better than a constant (0.96 and 0.94, not certain) and better than *own* on one tool of ten.
- The learned layer orders the passes of a tool well in T4 and T3 only and backwards in three. The measured height does better (rank above
  0.4 in six tools), again without any label.
- As in step 13, what carries over is the procedure, not the weights. A new microscope needs graded photos of its own.

### Life in MATWI (gate L)

Eight sets with a known end, reference tools and draws of step 11. Error as a share of a life; it is large because set 5 ends after three readings.

| | 2 tools | 4 tools | 8 tools |
|---|---:|---:|---:|
| No sensors | 0.896 | 0.895 | 1.091 |
| Step 13's three modalities | 1.010 | 0.893 | 1.080 |
| Photo reading | 0.912 | 0.792 | 1.008 |
| Photo reading and three modalities | 0.851 | 0.817 | 1.039 |
| Ratio of the last row to no sensors | 0.95 [0.88, 1.21] | 0.91 [0.86, 1.11] | 0.95 [0.88, 1.22] |
| Sets improved | 4 of 8 | 4 of 8 | 2 of 8 |

- **Missed:** the ratio looks good, but it is set 5 (4.35 to 3.69 lives with 2 tools). On half of the sets or more the forecast gets worse.
- With 2 tools the new reader repairs the harm done by step 13's (0.84 [0.64, 0.98], better on 6 of 8).
- What limits MATWI's life forecasts is not the reading. Each set was cut at other settings, and an error of about 40% in wear is still large
  against a course that ends at one threshold.

## 4. Synthetic tools for Nonastreda (D-122, gate S)

**Is there a validated method?** There is no method that is validated for ten tools. There is a protocol that reviewers accept:

| Requirement | Here |
|---|---|
| Generator fitted on training tools only, again for every split | yes, also inside the inner splits |
| Links between modalities and passes preserved | features of a real tool are moved as a whole |
| Compared with real data only and with simple augmentation | C-Mixup (NeurIPS 2022) |
| Negative control | a generator whose features belong to the wrong wear |
| Fidelity measured, not shown in a picture | life distribution, classifier |
| Scored on unseen real tools only; synthetic tools never counted as n | yes |

The literature agrees on the limit: synthetic data brings the assumptions of its generator, not new observations. Mixing it naively with real
data biases inference (Abdel-Azim, Wang and Lin, 2026, submitted; Byun et al., 2025). Gains are reported when a physical model adds knowledge the
learner lacks (Xiong et al., 2023, on a large simulated fleet).

| Life error | 2 tools | 4 tools | 8 tools |
|---|---:|---:|---:|
| Real tools only | 0.224 | 0.214 | 0.142 |
| Real and 50 synthetic | 0.227 | 0.215 | 0.149 |
| Synthetic only | 0.235 | 0.212 | 0.164 |
| Real and C-Mixup | 0.224 | 0.211 | 0.143 |
| Real and **broken** generator | 0.215 | 0.210 | 0.139 |
| Ratio, synthetic to real only | 1.01 [0.90, 1.18] | 1.00 [0.94, 1.08] | 1.05 [1.00, 1.16] |

- **Gate S missed on every point.** The broken generator is as good as the right one, so what little changes is not information about wear.
- **Fidelity is not good enough either.** The lives look right (the unseen tool lies within the middle 90% of synthetic lives in 95% to 98% of the
  draws). But a classifier tells each unseen real tool from synthetic ones: 0.75 on average where 0.5 is chance, whichever way it stands out.
  Averaged with the sign this looks like a perfect 0.52, which would have been misleading.
- **Why:** what is missing is how tools differ from each other. Ten tools show ten examples of that, and a generator fitted on them cannot show an
  eleventh. The wear model with its prior from the two other datasets already holds the same knowledge, openly, as a prior.
- **What can be defended in a paper:** the protocol and this negative result; synthetic tools for testing code and power; the prior from other
  machines. **What cannot:** a larger n, narrower intervals or a better score because of synthetic tools.

## 5. The three modalities

| | Time series | Photos | Text |
|---|---|---|---|
| Nonastreda, life | in the reader *three* | in the reader | in the reader; adds about 1% with 4 and 8 tools, costs 9% with 2 |
| MATWI, wear | corrects the photo reading; no gain | **the band; carries the result** | corrects the photo reading; no gain |
| Synthetic tools | generated | generated | generated |

All text is still written from sensors and settings. Independent operator notes do not exist in these datasets.

## 6. Limits

- All ten Nonastreda tools have been scored before. Every Nonastreda result here is exploratory.
- In MATWI ten of the eleven unseen sets had been scored in step 13 with another reader; their photos had not been looked at.
- Gate M passed by a small margin, and the interval of its ratio reaches 0.99.
- The edge finder is wrong on the most broken Nonastreda edges at the end of life (3 of 16 photos checked).
- Only 40 photos per MATWI tool and 22 per Nonastreda tool were encoded, to keep the run on this computer.
