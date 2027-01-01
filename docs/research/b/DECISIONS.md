# Decisions of track B (append-only)

Numbers B-001... are local to this track. Entries for the central ledger are in `integration/`.

- **B-001 (26 Dec 2026).** Order of authority: task file, then amendment 1 for the candidate, then the repository's rules. V3 is the control, the evidence field the candidate.
- **B-002.** `CLAUDE.md` says heads never see total exposure. The task file requires exposure since the start in the time features and allows it "in process, positional or clock modules only, with
  clock-only controls". Exposure therefore enters only through the clock module; a clock-only and a no-exposure variant are mandatory arms. Asset name, pass number and final length are never inputs.
- **B-003.** One event = one physical recording. A *release group* = everything delivered between two consecutive queries: no forecast can be made in between, so its order cannot matter. All
  slots of a group see each other and earlier groups.
- **B-004.** Fresh reveal at pass end k: the recordings of pass k and the photos of pass k-1, which arrive after query k-1. Source groups for the eight masks: Nonastreda {force}, {tool photo}, {chip and
  work photo}; MATWI {force and vibration}, {sound}, {tool photo}; NASA {current}, {vibration}, {sound}.
- **B-005.** The age in the event metadata is the age at release, not at the query, so that an encoded prefix never changes. Time since release reaches the decoder through the query clock and the gain
  network through its offsets.
- **B-006.** `q` in the gain input is the query after the first decoder layer. It has seen the common prefix only, never the reveal.
- **B-007.** `h(S)` is the mean of the slots of the last surviving release group, or the start state. The order inside a group is arbitrary, so one event cannot be singled out as "final".
- **B-008.** Generated clauses are views of recordings. They become evidence only when the feed of their recording is lost (`choose` of the foundation). `derived_views: all` adds them as later groups for the
  text ablation.
- **B-009.** MATWI publishes no cutting seconds. Its exposure stays in sensor megasamples behind its own clock transform, and lifetime on MATWI is an unsupported cell.
- **B-010.** New real labels found in the raw files: MATWI `type` (flank wear, adhesion, both) is an expert description of the damage pattern, coded as two labels that can coexist. Nonastreda `image_label` (sharp, used,
  dulled) overlaps widely in wear (sharp up to 70 um, used 43 to 137, dulled 65 to 347), so it is not a bin of the wear reading; its rubric is undocumented, so the grade task is exploratory.
- **B-011.** Bearing data: CWRU gives seeded faults per bearing, XJTU-SY failure modes found after run-to-failure on 15 bearings. A bearing is the unit of every split. The final failure mode of an
  XJTU-SY bearing labels its last recordings only; early recordings are unlabelled, never "healthy". CWRU and KAIST have one normal unit each, so detection status has no asset-level support there.
- **B-012.** Clips: a recording enters Mantis and the multiscale patches as the same 16 windows of 512 samples at 1 kHz (step 13), so both see identical inputs. NASA's 250 Hz levels are not upsampled.
- **B-013 (26 Dec 2026, asked for by the owner).** A missing quantity is first worked out from what was recorded, then checked where the truth is known, then built in with its limits. Only what cannot be
  identified stays missing, with the reason.
- **B-014.** Spindle speed is measured per recording (`conditions.rotation`) and replaces the published value where the lines are clear. See FINDINGS F-1 to F-3. The length of the recorded stroke enters as a
  setting. Both come from the recording itself, so they are causal; a query knows them only from earlier recordings. Arm without them: `measured: false`.
- **B-015, corrects B-010.** The Nonastreda grade is not independent. The data paper gives its rubric: an expert mapped the measured flank wear to sharp (below 71 um), used (71 to 110) and dulled (110 and
  more). The grade task is a coarser reading of the wear task and never counts as a second outcome. `tool_label` was derived from force amplitude (dataset card), so using it as a target would leak the input; it is not read.
- **B-016.** The paper says that Fz drifts and was reset every one to three passes, and that it can serve as an implicit position code. Offsets are removed from every window (step 13), so this code does not reach the model.
- **B-017 (26 Dec 2026).** A forecast without the concealed recordings must equal a rerun in which they were never made. The tests of this rule found four leaks of our own, all corrected, each with a test
  that fails on the old code: the time since the last recording counted the reveal itself; the wall age of a recording was taken relative to its neighbours of the same group; elapsed time was counted from
  the earliest delivery of the whole row, which at a first query is the reveal; and (earlier) a prefix cut out of the last query missed the clause of a late photo.
- **B-018.** The wall age at the time of a query stays unknown, because no data set gives the wall time of a query apart from its recordings. Wall times that exist (MATWI recordings) are used between recordings only.
- **B-019.** A channel marked unusable is replaced by a learned `missing` vector before the first attention layer, its stored values are set to zero on loading, and it enters no quality number. NASA stores values
  up to 1e34 in such channels; in MATWI one dead force channel made the clipping share of the whole recording 100%.
- **B-020.** A query that nothing has reached keeps its clock forecast for lifetime and wear and abstains from fault statements with `insufficient_evidence`.
- **B-021 (26 Dec 2026).** Router strength and scale are chosen from the registered grid (beta 0, 0.5, 1, 2; tau 0.25, 1, 2) by validation loss after two epochs of refinement from the same weights; ties go to
  the weaker router. The first fixture campaign had both fixed at 1; predicted gains there were near 0.05 to 0.1, so the router hardly moved. Every routed arm, also the ones without paired
  supervision, makes the same choice in the same way. How often beta = 0 wins is reported: then the arm is the plain model.
- **B-022.** Corrections are fitted on the teachers' cross-fitted forecasts, but a student uses only the share of them that lowers the loss on its own validation assets (0 to 1 in quarters; ties and tasks
  without a validation label: none). Reason: in the first fixture campaign the correction of weak teachers multiplied the damage logits of the students by 9.8 and raised the loss from 0.92 to 1.44.
  The ablations and explanations of a student use the same accepted numbers as its sealed forecast; before, the ablation compared uncorrected with corrected forecasts.
- **B-023.** A teacher may leave out a group of assets (`teacher.groups`), as the task file allows. The full campaign uses five groups and leaves out every pair of them: ten teachers per fit, and four teachers with
  different training populations for every asset, which gives the transfer variance.
- **B-024 (26 Dec 2026).** Mixed precision (`amp: bf16`) covers the encoder, transformer and decoder. Heads and utility networks run in float32 and every loss in float64. The setting existed before without any
  effect; a test now shows that it changes the numbers, and by how little.
- **B-025.** The CPU pilot reads clauses as hashed words, uses one hiding pattern and no damaged copies, because the laptop is shared: with seven other compute processes the native tokens of all data sets would take
  many hours. The registered campaign takes them all, on a GPU.
- **B-026 (26 Dec 2026).** A search for functions that no stage calls found parts that were written and never run: the normal-only surprise control, the alarm threshold, the deletion test, the three-way contrast and single
  older recordings. They are now connected: stage `detect`, tables `interactions.csv`, `conflicts.csv`, `regimes.csv`, `ages.csv`, `deletions.csv`. Functions without a use were deleted.
- **B-027.** An onset bracket can hold looks that nobody could judge. They are no monitoring times: the look before the bracket is followed by the first one after it. A second bracket on the same asset means a verified reset and
  starts a new episode; every episode counts once.
- **B-028.** The first of several regions is large by chance alone. It is therefore compared with the expected largest of as many random deletions, not with their mean.
- **B-029.** Utility of older observations: teachers and students also see replays with silent stretches (`replays: -1`), in which a query reads the latest release that still arrived. Scenario `silent_<n>` tests it by age.
- **B-030.** `transfer.tuned` compares seven ways to use 0 to 8 target assets, `local` and `random` without any source knowledge. Every draw judges on another part of the target assets; within a draw all budgets and ways
  see the same ones. A clock whose unit the checkpoint never saw counts as unknown. Splits can hold out a device, a setting or a whole data set.
- **B-031.** Windows refused to replace a status file that another program held for a moment, and a campaign stopped. Writes are tried again for a few seconds on exactly these two system errors; the foundation is unchanged.
- **B-032 (26 Dec 2026).** A split by setting holds out one published condition per data set: cutting speed for MATWI, depth, feed and material for NASA, load for XJTU-SY. MATWI's complete settings table differs in every set, so
  holding out a row of it would be the split by tool under another name. The XJTU-SY bearings ran on one test rig; their loads are settings, not devices, so XJTU-SY has no split by device.
- **B-033.** Rejection of unknown faults: every fault class in turn is the one that nobody showed. Prototypes come from a third of the assets of the other classes, the threshold from another third, the test is the last third with all
  assets of the missing class. The threshold cannot depend on the missing class, and a test shows it. It needs two known classes with three assets each, otherwise the row says `unsupported`.
- **B-034.** The complete historical test suite, run in a clone, found that four files of this track edited Python's import path, which the repository allows in one adapter only. The scripts now run as modules
  (`python -B -m scripts.research.b.<name>`), the test doubles are loaded by name, and a test of this track checks the rule.
- **B-035 (26 Dec 2026).** The first pilot on real tools stopped twice, on faults that no synthetic test had touched. (1) Asking for the last query first replaced the stored history of an asset by a cut one. All synthetic assets had a late photo
  and took another path; every third one now has none. (2) A teacher whose tools were all needed for training had no validation loss, and "none" could not be written to its record. The test campaign now has such teachers.
- **B-036.** First recovery study (12 synthetic assets, `b-synthetic-task`, code `8cb5feb1`): **failed to test anything.** The plain network stopped after 3 epochs, was no better than a constant for the damage type (0.744 against 0.738) and got nothing
  from any source, so no method could find a gain. Two reasons, both in the design of the study: 6 training assets with one damage type each, and a world so smooth that a fresh recording added almost nothing to the history even for a perfect reader. The other
  three worlds were not run in that form.
- **B-037.** The worlds were rebuilt (`synthetic-b3`) before any other utility arm was looked at. Every pass now adds wear by chance, half of it visible in the force, and the damage type is drawn anew at every pass. `synthetic.truth` states the
  expected gain of each source for a reader who knows the rules, query by query; a test compares it with simulated outcomes in all four worlds. The size of the study was chosen with the plain network only: it has to read its sources before utilities
  can be judged. New table `recovery.csv`: true, realized and predicted gains side by side.
- **B-038 (31 Dec 2026).** The audit of the formulas found two places where V3 does something else than the wording of the plan. Both stay, and are written down now: a field that never varies in training is divided by 1 instead of 1e-6, and the loss of the next
  recording is averaged over recordings and not over coordinates. The reasons are in `v5/DECISIONS.md`, B5-059 and B5-060.
- **B-039 (31 Dec 2026).** Numbers of V3 and of the evidence field that the plan leaves open and that were only in the code. The field learns informativeness with a weight of 0.25 and the variance between populations of teachers with 0.1, both times the weight
  of the gain loss. Numbers of a calibration are drawn towards "no change" with a weight of 0.05 on their squared distance, because a fold has few validation assets. The linear probes have a ridge penalty of 0.01. The strength of the local correction in the arm
  `field` is learned in 200 episodes at a rate of 0.05. None of them was chosen by looking at a result.
- **B-040.** A step whose attempt was killed or failed puts away what that attempt had finished, in `left/<time>` of its own folder, and begins again; the state of the training stays (B5-067 says why).
- **B-041 (1 Jan 2027).** Batches are built with less work, and every batch is the same bit by bit: 24 batches and the feature scales of Nonastreda, MATWI and NASA were compared with the code before. (1) A prepared recording is opened once per process, read-only,
  and keeps its fingerprint. (2) What the recordings of an asset bring to the feature scales is computed once per asset; which assets are used is still decided by each fit. (3) Tokens stay in half precision, as they are stored, until they reach the network.
  Processor time of a batch of one asset and eight queries on the laptop: Nonastreda 387 ms before, 133 ms now; MATWI, without its tokens, 439 and 303 ms.
- **B-042 (1 Jan 2027).** The pretrained encoders run on the device of the job, 64 recordings at a time. Until now the token job held a GPU and computed on the processor, one recording at a time. A GPU does not give the same last digits as a CPU, so the job compares
  one recording per encoder first and stops if the tokens differ by 10 % of their size or more; the difference stands in its log. For comparison, measured on the laptop with two clauses: rounding in bf16 moves the tokens of Qwen by 1.7 and 2.2 % of their size against float32, and the two clauses are 106 % apart. All fits of a campaign read the same tokens. A version that no cache holds, such as a recording with one region hidden for an explanation,
  is computed on the GPU of the fit.
