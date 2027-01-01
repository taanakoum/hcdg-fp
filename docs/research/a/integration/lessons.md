# Entries for `.claude/skills/hcdg-lessons/SKILL.md`

To append after entry 41, under a heading "## Learned state models (track A, step 18)". The numbers continue the list; change them if other entries came first.

42. **A filter with a high effective sample size was wrong** (step 18: one run agreed with itself, three random streams differed by 50 um of wear and
    180 s of life). Rule: judge a particle filter by repeated runs with other random streams, on the real inputs, before any forecast is scored.
    Enforced by `--stage filter`, ladder `seeds`.
43. **A sampled constant cannot recover** (step 18: the lasting error of a sensor was drawn once per particle; after a few readings one draw
    survived). Rule: integrate constants out, or let them move.
44. **Nearly equal outputs of one network were taken for independent, exact measurements** (step 18: three rate readings, fitted errors of 1 to 4%
    of their scale). Rule: give every coordinate its own lasting error and a floor on the passing one; test with a constant offset in one coordinate.
45. **Cross-fitting shifted a reading against the truth** (step 18: a reader fitted without a fast tool reads all rates low, so readings
    correlated with the truth by -0.3 to -0.7 between tools). Rule: predict deviations from the mean of the reader's own training tools, and check the sign
    of a cross-fitted reading with random features, where it must be zero.
46. **Choosing among candidates inside training biased the gradient by 40%** (step 18). Rule: check the gradient of a new sampler against an
    exact one, separately from its value.
47. **A study of hours lost its result at the last line** (step 18: one missing value could not be stored). Rule: write each finished part of a
    long run to its own file, and run the storing code once on a case with a missing value before the long run.
48. **A change was committed after running only the tests that seemed to be affected** (step 18: a longer path broke a shape test in another file).
    Rule: after a change of a shared constant, search all tests for its old value.
49. **Fixed budgets had quietly made the model smaller than planned** (step 18: 20 epochs and 30 steps, set while testing, were still in the
    configuration of the real runs; the loss was falling when training ended). Rule: every length of training ends by a rule on tools left out, and its
    curve is stored. A fixed number is only an upper bound; if the best point is the last one, raise the bound. Before a long run, compare the
    specification with the code number by number in a test file.
50. **A stage depended on what had run before it** (step 18: the joint steps drew the graph's dropout from the global random numbers, so a row resumed
    from a checkpoint differed from a fresh one). Rule: every stage sets its own seed at its start; test by running it twice in one process.
51. **A mixture never found its second part** (step 18: the spread had been measured with the foreign readings in it, so none of them looked
    foreign, and gradient steps did not lead out of that). Rule: start a mixture by a few rounds of closed-form estimates, and test that a known share is found
    and that a share of zero stays near zero.

Found while building V4 (step 20):

52. **Tools that chose the length of the training were still inside the readers before it** (step 20: left out of the last stage only). Rule: a tool that decides something is
    left out of every stage before that decision, back to the first scale that is fitted. Test: change the wear of that tool and compare the digests of everything
    that was made without it.
53. **Checkpoints were found again after the code had changed** (step 20: their names held the settings and not the source). Rule: the digest of the source files that made a result is
    part of its name.
54. **Two arms were called equal in wear because their ranks had been exchanged** (step 20). Rule: arms that must agree in a quantity get the same draws of it; what cannot be matched is
    counted, never replaced.
55. **The older model wrote the training target of the newer one** (step 20: the time of the limit came from the fit of V3.1). Rule: targets come from measurements; anything a
    model has filled in is an arm of its own.
56. **A default hid a missing setting until the first real job** (step 20: the variable with the raw data was set on the laptop and nowhere in the job files). Rule: before a submission,
    run a check that opens every input under the environment of the job, not of the laptop.
57. **Work done twice was counted twice** (step 20: two workers reported the same row). Rule: a queue is tested with at least two workers, and the sum of what they report is compared
    with the list.
58. **An average over the answered questions rewards failures** (step 20: failed forecasts were left out). Rule: a missing answer leaves the average undefined. Test: an arm that fails
    where its control is bad must not win.
59. **Models that read the same recording did not speak the same language** (step 20: each training tool was described by an encoder of its own, the forecast by another). Rule: a
    feature that a later network sees comes from one encoder. Test: training and forecast give the same numbers for one recording.
60. **Asking for one more time changed the path** (step 20: random numbers were named by the asked times). Rule: random numbers are named by the grid of the process. Test: more
    output times, same path.
61. **Tests passed with another PyTorch than that of the cluster** (step 20). Rule: tests run with the versions of the lock file.
62. **`a && b` does not stop a script under `set -e` when `a` fails** (step 20: the installer said INSTALLED after a failed check). Rule: `a || fail`, and a test that breaks each step.
63. **Nested fits ran out of tools** (step 20: a split inside a split left two tools for a fit that needs three). Rule: count the tools of the innermost fit for the real number of
    tools, not for that of the fixture.
64. **Comparisons with unequal numbers of splits** (step 20: the main arm had four pairs per tool, the others one). Rule: the lists decide which splits two arms share; what lies
    outside does not count, not even as a failure.
65. **A damaged model was copied, and the copy was damaged in another way** (step 20: a replaced `forward` still ran the weights of the original). Rule: a test that breaks a part checks
    that the fault is reported for the right reason. Damage by a hook, which goes along with a copy.
66. **The submission script was only ever read, never run** (step 20: its second phase refused to start while the first was waiting). Rule: imitate `sbatch` and `squeue` in a few lines and
    run every phase, in the order in which a person would send them.
67. **The parts were tested, the chain was not** (step 20: 565 tests passed, and the first job of the cluster would still have failed in its last row, because no test audited the main
    control). Rule: before a package leaves, run its first job once on the laptop, and every kind of row once through the real job runner.
68. **Tests were written from the code, so they agreed with whatever had been built** (track B: 81 of 237 demands of its plan smaller or missing while every test passed; track A: 196 of 458
    not as worded, among them a learned proposal that was switched off, a shuffled control that hardly shuffled, and comparisons that no job would have run). Rule: write the demand down
    from the plan, with its line, before looking at the code; type expected values from the plan; write a formula out a second time in the test; test the object that the real configuration
    builds and the job list that would really be sent; let somebody who did not build it judge. Enforced by `scripts/research/a/conformance.py`, which `submit.sh` and the packaging ask
    first ([how](../plan/README.md)).
69. **A cached state was found again although its readings had changed** (track A: the key named the events and not their values, so two circumstances of one tool could share a state). Rule: the
    key of a cache holds the values that went in, not only their names.
70. **A full disk looked like failing tests** (31 December: drive C had no space left). Rule: look at the free space before believing a test that fails while writing; test files go to the
    data drive.
71. **A control was blinded in one place and still saw through another** (track A: `no_rate_evidence` and `level_only` hid the predicted changes from the likelihood, but the history network
    read all of them; every test passed, and one audit missed it too). Rule: test a control by what must not matter. Replace everything it may not know by nonsense and demand that not one
    number of it moves, then open the gate on purpose and see the test fail. Close such a route at a single door that every caller has to use.
    The first repair closed three columns and left four others open (blur, saturation, clipping, missing samples, filed as metadata): write down what the control MAY know, and
    disturb everything that is not on that list.
72. **The pilot measured the easy part of a stage** (track A: one update per epoch never reached the particle number of the last third, so memory and hours would have come out too low). Rule: a
    pilot measures the largest configuration that the run will meet.
73. **More processes were planned for a card that was waiting for its processors** (track A: a training step with 128 particles took as long as one with 2,048, because starting the kernels
    took all the time). Rule: before packing a GPU, count the kernels of a step and compare the time to start them with the time to run them. If it is the start, make fewer and larger
    kernels, and choose the partition by processors, not by the speed of its card.
74. **The list of bad nodes was copied from one project and missed a node that another had met** (`ruche-gpu17`: 49 failed tasks in the RUL project, absent from the notes of HMM-model).
    Rule: collect node failures from the logs of every project on that cluster, with date and message, and keep them in a file that jobs read and extend by themselves.
