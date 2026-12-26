# Track A results

Every entry names the comparison registered in [PROTOCOL.md](PROTOCOL.md), what came out, and the file it was read from. Entries are added and
never taken back; a negative result is a result.

## R1. Cutting conditions that are not in the files (addition 23)

26 December 2026. [conditions.py](../../../scripts/research/a/conditions.py), [conditions-A.json](results/conditions-A.json), [conditions-BC.json](results/conditions-BC.json).
No forecast was scored; the wear of NASA and MATWI tools was used, that of Nonastreda tools was not.

**A. One setting for all ten Nonastreda tools?** Speed: yes. The lowest line of the cut lies at 66.6655 Hz (4,000 per minute) in 377 of 378 recordings,
within 0.05 Hz, and the medians of the ten tools differ by 4 parts per million (standard deviation). In one recording of T2 another line was taken for it. Lines at a half,
a third and a quarter are at the level of the noise, so the signal does not tell the number of teeth, nor whether 4,000 is the turns or the teeth per minute.
The share of a turn in the cut has a median of 0.42 and differs by 0.045 between tools; the registered bound was 0.05. Both predictions hold, the second one narrowly.

Feed and depth are not confirmed by this. The load of the first three passes differs between tools by 0.43 in log2 (standard deviation) and the cutting time per pass
by 0.16. The paper states one feed; the force cannot show it. The model does not need it: a constant difference between tools belongs to the lasting speed `u` of a tool.

**B and C. What does it cost not to know a setting?** Log density of the log wear rate of a tool left out, in nats, against a hidden setting whose effect the spread
between tools has to cover.

| Setting | NASA, 15 tools | 95% interval | Better | MATWI, 13 tools | 95% interval | Better |
|---|---:|---|---:|---:|---|---:|
| Known | +1.07 | +0.86 to +1.28 | 15/15 | -0.10 | -0.27 to +0.05 | 6/13 |
| Estimated from the load of three passes | +0.17 | -0.16 to +0.46 | 11/15 | -0.10 | -0.23 to +0.04 | 3/13 |
| Average setting, taken as certain | -2.51 | -4.47 to -0.96 | 3/15 | -0.02 | -0.07 to +0.02 | 4/13 |

The true setting lay within two standard deviations of the estimate in 96% (NASA) and 92% (MATWI) of the cases, so the estimate is honest but wide.

*By the registered rule* an estimated setting is **not used**: it does not beat the hidden one in both data sets. *What follows for the model:* no value is invented for
speed, feed or depth of Nonastreda. An assumed value treated as certain is the one choice that does harm. Whatever is borrowed from another data set carries a spread
between data sets, and that spread is varied (`partial@0.25`, `partial@1` in the transfer study).

## R2. How the work of the filter is spent (addition 16)

26 December 2026. [filter_noise.py](../../../scripts/research/a/filter_noise.py), [filter-noise.json](results/filter-noise.json). One fitted row (T4, seed 17),
8 queries, 4 random streams for each setting. No outcome was read. Commit `2be12cfa` with uncommitted files beside it (`clean: false`); the fitted
model came from the clean copy of `c3dfa885`.

Standard deviation between streams, average and 95th percentile over the queries:

| Cells | Particles in each | States | Risk at 300 and 600 s | 95% | Median life, s | 95% | Expected wear, um |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 256 | 7,680 | 0.0063 | 0.0183 | 27 | 72 | 2.0 |
| 60 | 128 | 7,680 | 0.0091 | 0.0254 | 38 | 108 | 2.1 |
| 15 | 512 | 7,680 | 0.0112 | 0.0393 | 39 | 128 | 3.5 |
| 60 | 256 | 15,360 | 0.0026 | 0.0083 | 24 | 71 | 1.1 |
| 30 | 512 | 15,360 | 0.0042 | 0.0117 | 33 | 101 | 1.2 |
| 120 | 128 | 15,360 | 0.0062 | 0.0188 | 25 | 69 | 2.4 |
| 60 | 512 | 30,720 | 0.0031 | 0.0083 | 11 | 30 | 0.9 |

*By the registered rule* 60 cells of 256 are used for every candidate and control: smallest spread of the risks among the settings with at most 15,360 states,
0.0026 against 0.0063 (gain 59%, needed 20%). The largest setting served as the reference and was not eligible.

*What is not met:* the median life still moves by 24 s between streams on average and by 71 s at the 95th percentile. The target of 5 s (F2) is missed even with
30,720 states. Part of it cannot be reached with more particles: the median of a forecast with a standard deviation of 500 s, taken from 8,192 independent
paths, moves by 1.25 x 500 / sqrt(8,192) = 7 s by chance alone. The risks at 300 and 600 s, which an alarm uses, meet their target of 0.01 at the 95th percentile. One tool is a narrow basis; the convergence
study (`--stage filter`) repeats the check on other rows. Times are not listed: the computer was shared with other work.
