# Step 7: observation heads

**Built**
- `scripts/extract_features.py` and `data/features/`: label-free features of 378 force recordings, 1,536 photos and
  1,116 log clauses. Every source file is checked against its registered checksum.
- `wp10_hcdg/features.py`, `heads.py`, `calibration.py`: ridge heads on log wear; calibration from left-out tools only,
  with a persistent error per tool and a discount for errors that repeat from pass to pass.

**One source at a time**, 90 inner splits, clock fixed by the exposure-only model (`results/step-07-*.json`):

| Head | Wear error (um) | Log score | MAE (s) | 90% coverage | Better tools |
|---|---:|---:|---:|---:|---:|
| Chip+work numbers + chip photo, same-unit differences x2 | 12.1 | **3.96** | 572 | 94.7% | 10 |
| Chip+work numbers, same-unit differences x2 | 13.4 | 4.02 | 596 | 93.2% | 10 |
| Workpiece photo tokens | 12.5 | 4.01 | 585 | 93.8% | 10 |
| Chip+work numbers | 12.5 | 4.08 | 613 | 92.1% | 9 |
| Log clauses on chip and workpiece, figures parsed | 13.3 | 4.10 | 604 | 92.4% | 7 |
| The same clauses, Qwen embedding | 13.9 | 4.13 | 590 | 90.5% | 9 |
| *Exposure-only* | – | 4.31 | 709 | 88.9% | – |
| Tool photo tokens | 18.1 | 4.84 | 763 | 79.6% | 6 |
| Force descriptors | 19.8 | 4.95 | 849 | 76.0% | 3 |

**What was learned**
- The workpiece photo carries most of the information. Its error differs little between tools (SD 4 um, against 9 um
  for force and for the tool photo), which is why it transfers to unseen tools.
- It is not a hidden clock. Evidence taken from another tool at the same exposure scores 5.42, and block plus exposure
  posing as a sensor scores 4.74; both are worse than no sensor.
- Counting repeated errors as independent loses almost the whole gain (4.29).
- Unit offsets and unit rates bring nothing beyond the tolerance, so B stays `single`.
- Force does not help in any combination tried.

**Selection** (D-032): each outer fold chose head and clock together. Result: log score 3.98, MAE of the mean 606 s, of the
median 570 s, coverage 96.5%. Without T1, T2 and T4: 4.03, 667 s, 648 s, 95.0%.

**Gate G2: passed, with one target missed.** With measured wear the process beats WP09's inspection model (430 s against 686 s,
both medians). Wear error of 12-13 um meets the 14-15 um target. Error within a tool is 14 um against a target of 10 um.

**Limits**
- The shortlist was drawn up after seeing average inner results of all folds, so the selected score is optimistic.
- A first exploration fitted heads on nine tools and looked at the tenth, for every tool. No forecast was made with it.
- Force evidence was applied one pass late in these runs, as for photos. The ledger in step 8 applies it on time.
- The heads learn expert grades of the tool photos, not independently measured wear.
