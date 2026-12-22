---
name: hcdg-lessons
description: Mistakes already made while building hcdg-fp and the check that prevents each one. Read before writing or running code in this repository, before quoting a number, and when a test fails unexpectedly. Update it at the end of every build step.
---

# Lessons from building hcdg-fp

Each entry gives what went wrong, the rule, and what enforces it. Keep only entries that would still change what
someone does.

## Integrity

1. **A test import modified the read-only submodule** (step 2). It tracks its `.pyc` files, and pytest workers do not
   inherit `python -B`.
   Rule: import HMM-model code only with `wp10_hcdg.adapters.hmm.module(...)`.
   Enforced by `tests/conftest.py` and `tests/test_repository.py`.
2. **A check that runs beside the thing it checks can finish first** (step 2). The submodule test passed or failed
   depending on worker timing.
   Rule: check side effects after the last test, not in a parallel test.
3. **Windows line endings break hash-pinned files** (step 0). The global git setting converts them.
   Rule: keep `core.autocrlf false` here and in the submodule.

## Data

4. **A count was taken from an index that includes missing runs** (planning: "127 of 133", correct 127 of 128).
   Rule: count recorded items from the event tables, and state the denominator's definition.
5. **An input file can leak through its length** (step 2). The original WP01 release stops each tool at its first
   "dulled" photo.
   Rule: for every input ask what decides its last row. If the answer is a label, do not use it.
6. **A value can be known only later even when its row is not** (step 2). 134 pass durations come from a recording
   released at a later pass.
   Rule: trace where each value comes from, not only when its row is released.

## Tests

7. **A guard that has never failed proves nothing.** For each new guard, break the code once and see it fail.
   Copy the package to a temporary folder for this; remove the link to the submodule with `rmdir`, never recursively.
   In step 8 this found two delay rules that no test covered.
8. **Expected provenance was slightly wrong in a way only an intervention showed** (step 2: a photo compared with
   itself). Rule: test a declared dependency by changing the input and watching the output.

## Numerics and computation

9. **An error that halves with the grid spacing has a cause at one node** (step 5). A node exactly at the wear limit
   was counted as fully crossed.
   Rule: plot error against spacing. If it falls only linearly, look at how the limit cuts a cell before refining.
10. **A parallel run swapped the machine to a standstill** (step 5): 5 processes each held 3 GB of transitions.
    Rule: multiply array sizes by process count before starting; hold one tool at a time. Set `OMP_NUM_THREADS=1`
    and `OPENBLAS_NUM_THREADS=1` for process pools.

11. **Two background commands shared one cache, and one ended by deleting it** (step 6).
    Rule: never chain cleanup onto a command that may outlive its timeout.
12. **The best candidate was the largest one offered** (step 6, process dispersion).
    Rule: after every selection check whether the choice sits at the edge of its range; extend, re-run, keep both.

13. **A long group of runs gave no output until its end** (step 7). Rule: write each group's result file as it finishes and time one
    split before starting ninety.
14. **Listing a results file printed outer-test scores of the baseline** (step 8). Rule: read only the `inner` keys of WP09's
    metric files.

## Maintaining this file

At the end of each step: add mistakes that were repeated or serious, correct entries that turned out wrong, and
delete entries that a structural change has made impossible.
