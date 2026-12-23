# Step 16: the final model, consolidated and checked against the plan

The owner asked to consolidate the final model, explain how it works and what it achieves, and make sure that it conforms to the plan. The
handbook sent along is identical to the one in this repository.

**Result**
- **One model, one description, one command.** [MODEL.md](../MODEL.md) explains it; `scripts.forecast` runs it. It is the model sealed in step
  10. Today's code rebuilds all 512 sealed forecasts: point values and evidence are identical, curves agree to the stored nine decimals.
- **The core conforms to the handbook.** The review, section by section, is in [COMPLIANCE.md](../COMPLIANCE.md). It lists every departure.
- **The review found a test that had been missed:** a speed of wear for each tool against one speed for all. The own speed forecasts wear
  better far ahead, which is what the handbook asks for. The average error of remaining life is the same.

No outer score was computed. The sealed files, the configuration and the submodule are unchanged. Rules were committed before scoring
(D-126 to D-130, D-133); results in D-131, D-132, D-134 and D-135.

## What was closed

| Gap in the handbook's list | Now |
|---|---|
| Output record of section 8 incomplete | `wp10_hcdg/record.py`: state with intervals and covariance, risks, evidence used and refused, warnings, computing time |
| Force did not touch the reported wear and speed (3.3) | One joint posterior. It also makes the wear estimate better: 10.0 against 11.1 µm, -1.1 [-1.6, -0.5], 9 of 10 tools |
| No single description or command | `MODEL.md`, `scripts/forecast.py` |

## What was compared (inner splits; the model is not changed by any of it)

| Question | Answer |
|---|---|
| A speed for each tool or one for all? Future wear | Own speed is better 16 passes ahead: 17.6 against 19.3 µm, -1.7 [-3.8, -0.4], half of it from T10. 8 passes ahead: no clear difference |
| The same for remaining life | **No difference on average:** 371 against 370 s [-78, +82]. Own speed is better on the four most extreme lives, worse on the other six |
| Is it better to date a late photo when it was taken? | **For the error, yes:** 383 against 413 s at 3 passes late, 393 against 464 s at 5; without force clearly (144 and 248 s). The log score slightly prefers the arrival date, because longer forecasts help T10 |
| Which error law? | A scale that grows with distance adds nothing. A Gaussian fits single readings slightly better than the Student-t (+0.027, 10 of 10 tools) |
| Discrete hazard, Kaplan-Meier? | 505 and 701 s against 367 |
| Treat all readings as independent? | 573 s, and the 90% intervals cover only 40% |
| Straight line through the photo readings? | 1,701 s with shrinkage, 3,057 s without |
| Do the warnings mark bad forecasts? | **No.** 350 s with a warning, 365 s without |

90 splits for the comparators and the error law, 40 paired splits for the rest.

## Still open

- **Pairing with A1rwW+M3:** its forecasts are on the cluster.
- **Not run:** GRU-D, CT-HMM, the neural variants I.7 B to H, a preregistration for new tools.
- **Only new tools can settle** the individual speed, the error law and the main result. The ten tools have no unseen outcome left.

## Checks

- Full test suite: 333 tests, none failed. The tests of this step (24) and the guard tests (25) ran again on the last code.
- Sealed forecasts, configuration, manifest, lock file, release package and handbook: unchanged against the state before this step.
- Submodule clean at `af87d7f`.
