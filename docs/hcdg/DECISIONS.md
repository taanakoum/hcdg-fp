# Decisions (append-only)

| ID | Date | Decision | Why |
|---|---|---|---|
| D-001 | 2026-12-22 | Repository lives in `D:\Project14\hcdg-fp` | Owner. Outside OneDrive, beside the raw data |
| D-002 | 2026-12-22 | Pin the submodule to `af87d7f`, not the newer `d82e40c` | The handbook audits this revision. The later commit adds only a lab study and changes one `.rca` file; labels are identical |
| D-003 | 2026-12-22 | Line-ending conversion is off in this repository and the submodule | WP09 checks SHA-256 of its files; conversion would break them |
| D-004 | 2026-12-22 | Stored WP09 results are the baselines; nothing is retrained | Owner |
| D-005 | 2026-12-22 | Outer leave-one-tool-out on 9 training tools, inner leave-one-tool-out within them | Owner asked for maximum training data with cross-validation for tuning |
| D-006 | 2026-12-22 | B is treated as a persistent tool location through a general `unit_id`; the setting is chosen on inner data | Owner asked for an inference from data that generalises. Evidence in `PLAN.md` |
| D-007 | 2026-12-22 | Registered 110 µm labels are reused | Owner |
| D-008 | 2026-12-22 | HMM synthetic-text generator is reused; the clock sentence is removed before any head | Owner; handbook I.4 forbids heads from seeing exposure |
| D-009 | 2026-12-22 | Selection score: equal-tool negative log probability in 60 s bins. Score against WP09: MAE and 90% interval score | Stored WP09 forecasts hold only mean, q05 and q95 |
| D-010 | 2026-12-22 | Stop after step 8 if no label-free model beats exposure-only on the inner score | The earlier lab version did not beat elapsed life |
| D-011 | 2026-12-22 | B follows the handbook's "Meaning unresolved" limits on claims, while the model represents it as a tool location | Step 1 tests support a persistent location; no source confirms an edge |
| D-012 | 2026-12-22 | `unit_offset` is the first unit setting to try, before `unit_rate` | Offsets cut held-out-run error in 10/10 tools; separate slopes added nothing |
| D-013 | 2026-12-22 | Training on passes after 110 µm becomes a tested choice, not a fixed rule (changes `PLAN.md`, Labels) | Wear accelerates sharply after the limit in T4, T5 and T8, which could distort a simple head |
| D-014 | 2026-12-22 | Every main result is also shown without T1, T2 and T4 | Their clocks are incomplete: missing run 1, 10 and 6-9 |
| D-015 | 2026-12-22 | Evidence rows come from WP09's overlay inputs, not the original WP01 inputs | The original stops each tool at its first photo labelled "dulled", so its length reveals the outcome. Shared rows are identical |
| D-016 | 2026-12-22 | Keep the registered clock, and mark the 134 passes whose duration is copied from a recording released later | Changing the clock would break the comparison with WP09. A machine would normally know its own cutting time; the largest effect is in `audits/clock.json` |
| D-017 | 2026-12-22 | Forecasts will be made at all 512 pass ends; only the evaluator selects the 357 eligible ones | Eligibility depends on the endpoint, so a query list in runtime data would leak it |
| D-018 | 2026-12-22 | A recording shared by several passes has no `unit_id`; the passes it may belong to are listed instead | Nothing says which pass it was recorded in |
| D-019 | 2026-12-22 | Work continues through the local steps without a stop after each one; failed gates and owner decisions still stop it | Owner |
| D-020 | 2026-12-22 | Repeated and serious mistakes, ours and the HMM project's, are kept as skills in `.claude/skills/` and revised after each step | Owner |
| D-021 | 2026-12-22 | Every step is checked against the original task and the handbook as well as `PLAN.md`; results go in `COMPLIANCE.md` | Owner |
| D-022 | 2026-12-22 | Selection rule, fixed before any score was computed: within each outer fold, average the 60 s log score over its 9 inner splits; among candidates within 0.05 nats of the best, take the simplest | I.9 asks for a predeclared score and tie rule |
| D-023 | 2026-12-22 | Process dispersion and grade noise are chosen by the marginal likelihood of the fit tools' raw grades inside each split. The clock exponent and the rows used (all passes, or those before 110 um) are chosen by the rule in D-022, with c = 1 and all passes counted as simplest | Sections 4.2 and 4.3; keeps the scored choices to 8 |
| D-024 | 2026-12-22 | The population prior is averaged over its hyperparameters instead of using one best value | Eight or nine tools leave the spread of rates uncertain; a plug-in value would be overconfident |
| D-025 | 2026-12-22 | Forecasts keep the probability that the limit is already reached. Knowledge that a scored query lies before the endpoint is never used | Section 8: retrospective query selection must not enter the filter |
| D-026 | 2026-12-22 | A wear node exactly at the limit counts as half below it | A node stands for half a spacing on each side; the strict rule failed the 1% tolerance at 0.5 um |
| D-027 | 2026-12-22 | Production grid: 0.5 um to 400 um, 49 rates | Coarsest grid tested that meets both G1 tolerances |
| D-028 | 2026-12-23 | Dispersion candidates extended from 0.4 to 0.8 and 1.6 after the first run chose 0.4, the largest, in most fits | A choice at the edge of its range is not a choice. The first run is kept in `results/step-06-no-sensor-narrow.json` |
| D-029 | 2026-12-23 | Penalty and training rows of a head are those with the lowest wear error when each fit tool is left out; the same left-out proxies calibrate it | Nested inside every split. Reusing them makes the calibration slightly optimistic; reported coverage is the check |
| D-030 | 2026-12-23 | Evidence is raised to (1 - r) / (1 + r), with r the correlation of consecutive left-out errors | Errors repeat from pass to pass; counting them as independent loses almost the whole gain (4.29 against 4.08). The update is generalised Bayes |
| D-031 | 2026-12-23 | B stays `single`: neither unit offsets nor unit rates improved the score beyond the 0.05 tolerance | `results/step-07-variants.json` |
| D-032 | 2026-12-23 | Step 7 shortlist, simplest first: exposure-only; chip+work numbers; the same with same-unit differences x2; plus chip photo (8 components); all photos. Each with clocks 1, 1.25, 1.5, 2. Each outer fold picks one pair by D-022 | Fixed before the joint head-and-clock run. The shortlist was drawn up after seeing average inner results of all ten folds, so inner scores of the winner are optimistic; only step 10 is a held-out check |
| D-033 | 2026-12-23 | Force and tool photo are not in the label-free core as separate heads. They stay as failed ablations and are tried once more in combinations (step 9) | Both score worse than exposure-only (4.95 and 4.84 against 4.31): their error differs too much between tools |
