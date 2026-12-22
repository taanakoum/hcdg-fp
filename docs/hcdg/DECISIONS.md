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
