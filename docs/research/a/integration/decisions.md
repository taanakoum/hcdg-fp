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
