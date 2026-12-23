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
    It came back in step 9: two workers wrote the same cache file and a third read it half-written.
    Rule: write to a temporary name and `os.replace` it, and remove duplicate jobs before starting a pool.
12. **The best candidate was the largest one offered** (step 6, process dispersion).
    Rule: after every selection check whether the choice sits at the edge of its range; extend, re-run, keep both.

13. **A long group of runs gave no output until its end** (step 7). Rule: write each group's result file as it finishes and time one
    split before starting ninety.
14. **Listing a results file printed outer-test scores of the baseline** (step 8). Rule: read only the `inner` keys of WP09's
    metric files.

15. **One missing row silently switched off a whole input** (step 9): its NaN spread through the principal components and was then
    read as "average photo". Rule: two different settings with identical scores are a bug until shown otherwise.
16. **A patch in one pool job stayed active in the next job of the same worker** (step 9). Rule: restore every patched name in the
    job itself, and run each control twice in different order when a number looks familiar.
17. **A slow run was slow for a trivial reason** (step 9: label files re-read 5,000 times). Rule: profile one unit of work before
    putting a loop in the background.

## Judging a result

18. **A sensor can fail as a reading of the state and still predict the outcome** (step 9: force says little about wear but much about
    total life). Rule: before dropping a source, test it against the outcome directly, not only through the state.
19. **A jump in accuracy is a claim to attack.** Rule: exchange the source between tools and refit (200 times), look for recording
    differences between tools, and find which descriptors carry the signal. A choice made after looking inside is a sensitivity
    result, not the model.
20. **Within one tool, remaining life and exposure add up to a constant** (step 9). Rule: evidence on remaining life can only be
    calibrated between tools; its effective sample size is the number of tools.

21. **A corrupted input was worse than a missing one** (step 9): dark, blurred photos read as a fresh tool, 2,977 s of error with 54%
    coverage. Rule: every sensor head needs a check that its input lies within the range it was trained on, and every robustness
    study needs a corruption that is not flagged. First built for force only; the photo heads needed it just as much.
22. **A number in a decision came from a throwaway script and could not be reproduced exactly** (D-044: 407 against 444 s). Rule: a
    figure enters `DECISIONS.md` only from a results file that a committed script writes.

23. **The scorer failed on the sealed forecasts** (step 10) because it had never been run on a file of that kind. Rule: before sealing, run
    forecast, seal, scorer and recomputation end to end on an inner split. After sealing only the scorer may change, and the change is reported.
24. **The seal records the commit at the end of the run.** Rule: do not commit while the outer run is going.

25. **Average coverage of 90% hid a tool with 16%** (step 10; already 41% in the inner results, and overlooked). Rule: read the coverage of every
    tool before a gate is called passed, and look first at the tools with the shortest and longest lives.

26. **A variance term was added that the calibration already contained** (step 12, F1). Rule: anything estimated on left-out tools includes the
    extrapolation between tools. Before adding a term, compare its size for the forecast tool with its average in the calibration.
27. **An unusual outcome need not have unusual inputs** (step 12: T10's force is ordinary, its life is not). Rule: check that a guard separates the
    failing tool before building on it; this needs no scores.
28. **A failed test means little without its power** (step 12, E3: 12% to 50%). Rule: simulate the test at the fitted settings before scoring.

29. **A covariate that helps one dataset can harm the next** (step 11: cutting conditions, NASA against MATWI). Rule: report every shared effect
    with and without it per dataset, and check whether the new dataset lies inside the range where the effect was learned.
30. **A guard against underflow stopped valid forecasts** (step 11). Rule: keep the scale of a long product of likelihoods in logs from the start.

31. **The compliance table said "done" for work that was only partly done** (review of 23 December: no force tokens, no common sensor features, no
    sensor transfer, several comparators missing). Rule: compare the status with the handbook's own list, item by item, not with the step's title.
32. **A quality rule made for one kind of recording masked good data of another** (step 13: 67 Nonastreda recordings without idle time, all NASA
    channels stored as smoothed levels). Rule: after masking, compare the usable share per dataset with the recorded share, and look at every
    difference before anything is scored.
33. **One tuning value did two jobs** (step 13: common weights and correction shared a penalty chosen on two tools). Rule: try a transfer method on
    simulated datasets that agree, half agree and disagree before it sees real scores; give the comparators the same freedom.
34. **The same reading can have different causes** (step 14: load raised by depth of cut speeds up wear in NASA; load differences between Nonastreda
    tools at one setting do not act the same way, and borrowing the effect made forecasts 43% to 84% worse). Rule: borrow the effect of what was
    set, not of a sensor value that follows from it, unless the target dataset confirms it.
35. **A later step touched what an earlier step had sealed or guarded** (step 13 edited `requirements.lock`, whose hash is in the release; step 14
    imported the discovery code in a script that makes forecasts). Both were found only by the full test suite at the end. Rule: run
    `test_step10_release.py`, `test_discovery_disabled.py` and `test_repository.py` with the first commit of a branch, and put additions in new files.

36. **A check was read through a pipe that hid it** (step 15: `pytest | tail && git commit` commits after a failing test, because the pipe returns
    the status of `tail`; an earlier commit and run had been chained to a failing test in the same way). Rule: `set -o pipefail` first, and look
    for the line with the number of passed tests.
37. **A prototype was better than the real thing because it saw later data** (step 15: the reference photos were the first five *sampled* ones,
    which reach far into a tool's life; with the true first photos the left-out error was much higher). Rule: build the reference in the
    prototype from the same passes that will exist at run time.
38. **An average near chance hid large deviations in both directions** (step 15: classifier real against synthetic 0.52 on average, 0.03 to 0.74 per
    tool). Rule: for scores around a neutral value report the distance from it as well.

39. **The test of the central idea was never run** (step 16: a speed for each tool against one fleet speed; nobody checked until after the
    outer tests). Two reviews had missed it, and the first version of the test measured remaining life although the handbook names future
    wear, which gave a different answer. Rule: before freezing, list for each part of
    the model the test that decides whether it stays, and the file with its result. A part without a file is not decided.
40. **A comparator was weaker than the handbook meant** (step 16: a slope without the shrinkage that section 13.1 names). Rule: copy the exact
    words of the requirement into the decision before coding it.
41. **Plausible warnings did not mark bad forecasts** (step 16: 350 s with a warning, 365 s without). Rule: score a warning like a forecast
    before calling it a measure of trust.

## Maintaining this file

At the end of each step: add mistakes that were repeated or serious, correct entries that turned out wrong, and
delete entries that a structural change has made impossible.
