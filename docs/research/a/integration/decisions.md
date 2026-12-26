# Rows for `docs/hcdg/DECISIONS.md`

Append in this order. `A-xx` stands for the next free `D-` number at integration time. Evidence is in [PROTOCOL.md](../PROTOCOL.md) and the named results.

| ID | Date | Decision | Why |
|---|---|---|---|
| A-01 | 2026-12-25 | Track A works in its own clone and branch, `step-18-a-progression` from the frozen foundation `def7d33` | Owner's prompt for Agent A |
| A-02 | 2026-12-25 | Development uses ten inner splits, one per tool: fold f forecasts the test tool of fold f + 1 and keeps its own test tool sealed. No outer split is scored | Every tool is forecast once by a model that has not seen it, and the ten sealed outer results stay untouched |
| A-03 | 2026-12-25 | Primary comparison: paired energy score of wear 200, 400 and 800 s ahead, `level_only` against `full`, at the same damage information, seeds 17, 43 and 101 | The question is whether the history says more about the future than the present wear does |
| A-04 | 2026-12-25 | The rate is judged at equal damage in two ways: both models are told the measured wear, or `full` is given the damage distribution of `level_only` | Otherwise a better wear estimate would pass for knowledge of the rate |
| A-05 | 2026-12-25 | Lasting errors of a sensor are integrated out instead of sampled, fade with cutting time and enter the law linearly | One surviving particle; forecasts moved by up to 1,744 s between random streams |
| A-06 | 2026-12-25 | The persistent rate is covered by 30 equal cells of its prior; Gauss-Hermite nodes stay as the reference | 15 nodes are 0.8 off in log evidence on a test case |
| A-07 | 2026-12-25 | Rate readings are deviations from the mean of the reader's own training tools | Cross-fitting shifted them against the truth: correlation -0.3 to -0.7 between tools |
| A-08 | 2026-12-26 | Four lasting errors per source and a passing error of at least 0.2 of the fixed scale; the share was chosen on training tools by a rule registered before | Three nearly equal rate readings were taken for exact measurements. `results/choice-floor.json` |
| A-09 | 2026-12-26 | Eight candidate steps per particle when forecasting, one when training | Rare jumps were met by a single lucky particle; in training the choice biases the gradient by 40% |
| A-10 | 2026-12-26 | Wear behaviour is not borrowed from other data sets | E8: worse on MATWI and NASA, no clear gain on Nonastreda. `results/transfer.md` |
| A-11 | 2026-12-26 | Speed, feed and depth of Nonastreda are treated as hidden, with a spread between data sets, and never filled in | One speed for all ten tools is measured (4 ppm). In NASA a setting taken as certain costs 2.5 nats per tool, an estimated one gains nothing certain. `results/conditions-*.json` |
| A-12 | 2026-12-26 | A learned degradation memory of 32 coordinates is an extension of V3.1, fitted on top of the finished process; V3.1 stays the primary model and is nested exactly | Asked for by the owner. Its gain counts as memory only if it beats an equally large network without a past and is found in made-up tools that have one |
| A-13 | 2026-12-26 | 60 cells of 256 particles instead of 30, for every candidate and control | Rule registered before: smallest random spread of the risks at no more than twice the work, 0.0026 against 0.0063. `results/filter-noise.json` |
| A-14 | 2026-12-26 | All readers and rows are fitted again after a second audit against the specification; rows fitted before are discarded unscored | Self-supervision ended while its loss was still falling, the joint stage had 30 steps at a constant rate, and smaller parts were simpler than written. PROTOCOL 27 to 35 |
| A-15 | 2026-12-26 | The relaxation of the transient rate is profiled on the training tools of each split; 1 per ks stays unless another value is better by more than one standard error over the tools | A slow transient and a lasting offset look alike with eight tools, so the value must not be read as a finding |
| A-16 | 2026-12-26 | Every stage that is fitted by gradient steps ends where two training tools left out are served best, then starts afresh on all of them for that many steps | One rule for the length of training, without looking at a forecast tool |
| A-17 | 2026-12-26 | The learned long step is a study of its own; forecasts always use short steps | Section 4.1 allows an approximation only with measured errors, and time is not what limits these forecasts |
