# Step 17: the shared foundation for the research extensions

**Date:** 25 December 2026. **Base:** `84d27d49522115567f1bcd8944e8901c12624db5`. **Branch:** `step-17-foundation`. No model, no training, no new score on real data.

**Hypothesis:** the chronology, splits and labels of steps 1 to 16 can be put behind one strict interface without changing what counts as evidence.
**Falsified if** the new prefix chooses other evidence than the ledger of step 8, the splits differ, or the old scorer gives other numbers. None of this happened.

## What was built

`p14_common`: records with units, the visible prefix with interventions, lineage, fit scopes, the wall around labels, proper scores, sealed predictions, job rows,
adapters to the existing data and code, synthetic test tools, and a command line. [CONTRACT.md](../../research/common/CONTRACT.md) describes it.

## What was checked

| Check | Result |
|---|---|
| Historical test suite, `scripts.forecast T3 --pass 20` and `--check`, in a separate clone | passed; 512 sealed forecasts rebuilt, largest difference 5.0e-10 |
| Evidence chosen by the new prefix against the ledger of step 8 (T1 and T10, three outages, every fifth pass end) | the same events and origins |
| Splits | 10 outer, 90 inner, 40 registered inner, the same as before |
| Old scorer through the new interface, stored WP09 inner forecasts | 526 s, as in step 4 |
| Assets | all registered raw files, encoder weights and caches present; those below 50 MB have the registered digest |
| Synthetic tools with a known effect | the reference forecast gains where a speed is hidden (0.154 [0.027, 0.285], 5 of 6 tools) and not where none is (-0.012 [-0.039, 0.033]) |

The last row is test data and says nothing about real tools.

## Found on the way

- MATWI: 94 photos without a recording sit at a wrong pass in the code of steps 11 to 15 (22 of them outside set 17). Details in CONTRACT.md. The old code is
  protected and stays; the new adapter places them by capture time.

## Limits

- Files above 50 MB were found but not hashed; `audit --full` does that.
- Changing these ten tools' split again cannot make a result confirmatory. Every new result on them is exploratory.
