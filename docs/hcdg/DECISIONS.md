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
