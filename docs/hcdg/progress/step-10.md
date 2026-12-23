# Step 10: sealed evaluation and release

**Result:** 352 s of error on the outer tests, against 503 s for A1rwWF and 701 s for elapsed life. The full account, with checklist and claims,
is the [release document](../release/README.md).

**How it was done**
1. Configuration frozen and committed (`d65b5d5`).
2. Forecasts made with the test tool's grades and endpoint hidden (`80ab16b`), then sealed and committed (`ce39342`).
3. Only then scored, and repeated by a script without project code: 572 numbers agree.

**One correction after the seal:** the scorer stopped with an error because the outage views were stored without their event names. The names are those
of the main forecast in the same file. Only the scorer changed; no score had been shown and the sealed files are untouched.

**G3 on the outer tests:** 150 s better than A1rwWF [-318, +6]; better than elapsed life on 7 of 10 tools; bias in the last 600 s -29 s; coverage 90%.
All criteria hold. The interval just includes zero.

**Different from the inner results:** without photos the error is 345 s, not higher than with them (352 s). On inner splits photos saved 36 s, also within
the noise. Photos improve the intervals in both. The model was not changed because of this; it would be a choice made on outer data.

**Main weakness:** T10 lasted longer than every training tool. Forecasts are 1,046 s too short and the 90% interval covers 16% of the queries
(inner: 41%). The force evidence makes this worse: without it T10 has 919 s of error and full coverage. The gate only asks for average coverage and
did not catch it.

**Inner against outer:** 367 against 352 s. The scales of the errors hardly change between 8 and 9 training tools.

## End-to-end diagram (handbook 3.4)

| Box | Code |
|---|---|
| Wear and rate, positive steps | `dynamics.py`, `numerics.py` |
| Force, tool photo, chip and workpiece, derived report | `features.py`, `contracts.py` |
| Calibrated evidence | `heads.py`, `calibration.py` |
| Quality and release events; ownership | `contracts.py`, `lineage.py` |
| Asynchronous posterior | `filter.py`, `train.Online` |
| First passage, risk, outputs | `survival.py`, `eval.risk` |

One deviation: force enters as evidence on total life, after the filter, not as an observation of wear.

## Check against PLAN.md, the task and the handbook

All eleven steps of the plan are done locally. Not done, by design or for lack of data: matched A1rwW+M3, transfer to other datasets (G6), new tools (G7),
and pushing to GitHub, which needs an address from the owner.
