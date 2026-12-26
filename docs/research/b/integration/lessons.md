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
