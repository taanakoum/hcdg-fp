# Step 8: lineage and replay

**Built**
- `wp10_hcdg/lineage.py`: which released evidence counts, once, with a reason for everything left out.
- `Replay` in `wp10_hcdg/filter.py`: late or replaced evidence restarts from its own origin.
- `Online` in `wp10_hcdg/train.py`: real tools, event by event.

**Checks**

| Requirement | Result |
|---|---|
| Five fixtures of section 21 | pass (`tests/test_hcdg_lineage.py`) |
| Delayed replay equals a fresh run | identical bits, synthetic and real tools |
| Event-by-event equals the batch filter, 90 splits | largest difference 0.0 |
| Changing photos from pass 20 on | forecasts up to pass 20 identical |
| Lost photo against lost encoder output | different evidence, as required |
| Tests broken on purpose | 6 of 6 breakages now caught; 2 were missed at first and got a new test |

**Gates G0 and G1: passed.**

**Stop rule: passed.** The label-free model beats exposure-only by 0.33 nats per query (95% interval 0.13 to 0.62), on 9 of 10
tools (`results/step-08-core.json`).

**Against A1rwWF**, 40 shared inner pairs:

| | This model | A1rwWF |
|---|---:|---:|
| MAE of mean (s) | 618 | **526** |
| MAE in the last 600 s (s) | **151** | 434 |
| Bias (s) | +243 | +16 |
| 90% coverage, width (s) | 95.7%, 3,626 | 94.8%, 3,773 |
| 90% interval score (s) | **3,736** | 3,938 (3,349 after WP09's inner recalibration) |

It loses by 92 s overall (interval 10 to 178; worse on 7 of 10 tools) and is far better close to failure.

**Run time** on this laptop, one thread: 43 ms per forecast (median), 70 ms at most, 2.8 GB peak per process. Fitting takes about
1 s per split once the grade tables are cached.

**Contract change:** with a wall clock, a report may arrive before the encoded photo it was made from, but not before the photo
was taken. Section 21 needs this.
