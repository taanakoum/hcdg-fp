# Lessons of track B for `hcdg-lessons`

1. **Written, tested in part and never run.** Eight functions had no caller, among them a required control, the alarm threshold and the deletion test. They had been counted as done. Rule: before a step ends, list the functions that no stage
   calls, and connect or delete each one.
2. **A forecast without the concealed recording has to equal a rerun in which it was never made.** This one test found four leaks that reading the code had missed, all of them clocks. Rule: write this test before the network.
3. **A setting that does nothing.** `amp` was read, checked, stored in every manifest, and used nowhere. Rule: for every setting one test that shows a different result.
4. **A correction that helps the teachers can hurt the student.** Calibration numbers fitted on small teachers multiplied a student's logits by 9.8 and raised its loss from 0.92 to 1.44. Rule: whatever comes from another model is accepted on the
   student's own validation assets, or not at all.
5. **The first of several is large by chance.** The best of eight regions beats an average random deletion even if no region matters. Rule: compare the best of k with the best of k random ones.
6. **A clock factor that was our own.** Four recordings per set suggested that a recorder ran 1.2% off. With all recordings and the rate of each file the factor was gone. Rule: check a correction factor on all the data before writing it down.
7. **YAML reads `null` as nothing.** A world named `null` became the default world. Rule: quote names, and test that each configuration says what its file name says.
8. **The old tests know the rules of the house.** Four new files edited Python's import path, which `tests/test_repository.py` forbids. The tests of the new track passed; only the complete historical suite showed it, near the end. Rule: run the
   historical suite with the first commit of new scripts or tests, not with the last.
9. **What follows a network is part of its state.** An averaged teacher moved with every update but was not in the file that a stopped fit leaves behind. The fit went on without an error and ended somewhere else. Rule: test a resume by comparing with
   an uninterrupted fit, for every loss that a stage can have, and compare everything that moved, not only the network.
10. **A selection by name finds nothing without complaint.** Another version of a library calls the attention maps of DINOv2 `q_proj` and not `query`; maps of low rank would have been put into the other encoder only. Rule: count what a pattern
    selects and compare it with the number that has to be there.
11. **Equal does not mean equal bits.** Two equal fits on a CPU with two threads differ in the sixth digit. A test for exact equality failed for that reason and hid the real error behind it. Rule: compare a difference with the size of the effect.
12. **An edit can remove a function that only a late stage calls.** No test of the edited file failed. Rule: one test that every name taken from another module exists.
13. **`max` can hide a broken number.** `max(0.0, nan)` is 0.0. The GPU check and the audit compared the largest difference with a limit and would have passed on forecasts that were not finite. Rule: every check that takes a largest
    difference uses `common.largest`, and has a test with a NaN in it.
14. **Passed tests do not show that the plan was built.** 81 of 237 demands were built smaller or were missing while every suite passed, because the tests had been written from the code. Rule: before a campaign go through the plan line by line and look
    for the code that the campaign itself will run; somebody who did not write it judges.
15. **A control has to be closed at every door.** Networks that should see only clocks were blind in the history and read the recordings in four later modules. Rule: test a control by changing what it must not see and comparing its forecast, not its settings.
16. **Synthetic assets hide what real ones lack.** One clock in minutes, a data set without published settings and two without a common task stopped the campaign, and none exists in the synthetic world. Rule: run every stage once on real recordings with tiny
    networks before the long fits.
17. **What teaches the student also selects it.** Teachers were kept from the test assets but not from the validation assets. Rule: write down for every number which assets have reached it, and do so for the choice of epochs and settings too.
18. **One long run stops a team.** Several agents shared one queue, and a run of 25 minutes blocked it. Rule: short runs while others work, long ones at the end; watch free memory before the processor.
19. **Judge the wording, not a summary of it.** The second pass gave every binding line of the plan a row with its demand and its proof (`v5/conformance.csv`), and calculated every formula again without the code of the model. Rule: expected values are typed from the
    plan; the first job on the cluster refuses a commit if a named test has failed, was skipped or never ran (`scripts/research/b/plan_check.py`).
20. **A run that ended by its time limit has shown nothing.** The audit called a loss of frozen parts an error, and its test had only timed out the day before. Rule: exit 124 is an open point, not a pass; split the file and run the rest.
21. **A check of the control is no check of the model.** Two devices were compared for the networks of V3 only, with a wider tolerance than the plan's. Rule: a check lists the kinds of arithmetic that it has seen, and the new model comes first.
22. **An audit from the plan to the code sees only what the plan names.** A least value of a tenth stood in the code, in no plan and in no decision; the plan test had read another constant. Rule: look up every number of the code as well, and let a test call the function
    that the campaign calls.
23. **A total that is typed goes stale.** The runbook kept the size of an older campaign in one table while its own table of waves was right. Rule: test that totals in a document agree with their parts.
24. **A check that asks one sample sees one sample.** The audit of gradients and leaks took the first data set of the alphabet, which has one source and no lifetime, so it called healthy parts dead and never saw a view that conceals something. Rule: a check names what
    it has looked at, and runs on every data set or on the richest one.
25. **Break the code on purpose.** 38 errors were put into the formulas one at a time; the tests caught 34. The other four formulas were right, but nothing would have noticed a change. Rule: after a round of conformance tests, plant errors in a clone, first run the tests
    there without one, and write a test for every error that survives.
26. **Kill it at every point, not at a good one.** Going on after an interruption was tested by stopping between two epochs. A time limit does not choose its moment: a teacher that was ended between its weights and its forecasts could never be finished. Rule: a test
    of interruption leaves behind everything that a step can write, and the step has to end well after it.
27. **A check needs no more memory than what it checks.** The audit held every graph of an update at once and died on the longest histories, without a word, because the crash came from below Python. Rule: checks go through a batch in the same pieces as the training;
    switch on `faulthandler` in long runs, and read a run without its last line as a crash, whatever its exit code says.
28. **Affected files are not all files.** For a day only the test files that a change seemed to touch were run, and three tests elsewhere had gone stale: they would have stopped the first job on the cluster. Rule: before a commit is released for the cluster, every test
    file runs once at that commit, and `plan_check.py --results` reads the outcome.
29. **A job that holds a GPU is no job that uses it.** The token job asked for a GPU, checked it, and then computed on the processor: `device` was a parameter that nobody read. Rule: a parameter that is not used is an error, and the log of a GPU job says what ran where.
30. **Measure the processor before packing the card.** More fits per GPU would have changed little: each of them spent its time opening, judging and converting recordings again. Rule: profile one batch first; what all fits share is done once, before they are forked.
31. **A passed GPU test does not prove a sound GPU.** `ruche-gpu16` passed a short test and broke 20 minutes later under load, and every restart went back to it. Rule: test for a while and over most of the memory, count failures by node, and never submit again without
    excluding the node. `SBATCH_EXCLUDE` in the environment had no effect there; `--exclude` works.
