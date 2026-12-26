# Findings about the data (append-only)

Each entry: question, method, check, answer, limit. None of them used a wear or life label.

## F-1. Spindle speed of the ten Nonastreda tools: 4,000 rpm

Speed, feed and depth are listed as unknown in the audit. The force has lines at 66.65 Hz and at its multiples, the one at 266.6 Hz among the strongest. `conditions.rotation` finds the comb of a turning cutter in
one recording.

- **Check where the truth is published (MATWI, 4 recordings of each of 17 sets):** ten sets at 3705, 3184, 2866 and 2547 rpm are recovered with one common factor of 0.988, constant within 0.1%. The factor belongs
  to the recorder's time stamps. The only wrong estimate (set 14, first recording) has a contrast of 1.3 decades; the limit is 1.5.
- **Answer:** 4,000 rpm in all 512 recordings (5th to 95th percentile 3999.9 to 4000.0). Four teeth are likely (line at four times the speed), not proven.

## F-2. Feed of the Nonastreda tools: one tool about 20% faster, one about 20% slower

The paper states one set of parameters. Every recording is one uninterrupted straight stroke. It lasts 98.3 s for T1 to T8, 82.3 s for T9 and 123.2 s for T10: ratios of 1.195 and 0.798 at the same spindle speed.

- **Answer:** the feed was probably at 120% for T9 and 80% for T10, if all strokes are equally long. The path length is not published, so this stays an inference.
- **Tried and dropped:** the spacing of feed marks in the workpiece photos. The photos are aliased (moire of crossing arcs, near-mirror symmetry up to 0.89), so a spacing cannot be read.
- **Not identifiable:** axial and radial depth. Force shows only the product of depth and feed.
- **Consequence to test, not to tune to:** T10 is the tool with the worst historical coverage (7 of 43). If life follows the length of the cut and not the time, its life in seconds is about 25% longer. The
  stroke length is an input for every tool alike; no rule mentions a tool.

## F-3. MATWI's settings table does not agree with its recordings

| Set | Published rpm | Measured rpm | Reading |
|---|---|---|---|
| 1 | unknown | 1991 | 100 m/min with a 16 mm tool (1989 rpm) |
| 2 | 2547 | 2387 | 120 m/min with 16 mm; the readme says 15 mm for all sets |
| 3 | 3184 | 2987 | 150 m/min with 16 mm |
| 15 | 2547 | 2863 | the speed of set 14 |
| 16 | 3184 | 2548, later 3186 | the speed changes within the set |

Four recordings per set were read; the prepared data hold one estimate per recording.

## F-4. The same steel in two data sets

Nonastreda is C45 according to its paper, MATWI's sets 1 to 11 are CK45. Both name steel 1.0503/1.1191. This makes a transfer test with matched material possible.

## F-5. The Nonastreda grade repeats the wear measurement

Binning `flank_wear` at the paper's limits of 71 and 110 um reproduces `image_label` in 487 of 512 inspections; the other 25 lie in neighbouring classes except 2 (graded dulled, measured below 71). The
grade is therefore a coarse, slightly noisy reading of the wear task and never a second, independent outcome (B-015).

## F-6. Speeds of all recordings, and a correction of F-1

`scripts/research/b/check_conditions.py` compares published and measured speed over every prepared recording (table: `support/conditions.csv`).

- **MATWI, 16 sets with a published speed:** 13 agree. The median ratio of measured to published speed is 0.9995, and the 13 lie between 0.998 and 1.004. Sets 2, 3 and 15 disagree (0.935, 0.937, 1.128), as in F-3;
  some recordings of set 16 run at about 2,560 rpm instead of 3,184.
- **Correction.** F-1 reports a common factor of 0.988. It came from four recordings per set read with one nominal sampling rate. The prepared data use the rate of the time stamps of each file, and there the factor is gone. In exchange,
  single recordings scatter: the middle 90% of a set spans about 0.7% to each side.
- **Nonastreda:** all ten tools at 4,000 rpm. The strokes last 96 to 97 s for T1 to T8, 81.1 s for T9 and 122.0 s for T10, so the ratios of F-2 hold.
