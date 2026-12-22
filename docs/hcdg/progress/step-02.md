# Step 2: event, parent and outcome tables

**Built**
- `wp10_hcdg/contracts.py`: table columns, allowed units and roles, and every integrity check.
- `data/events/`: 3,920 evidence rows and 5,482 parent links, from `scripts/build_events.py`.
- `data/outcomes/`: wear readings, endpoints and targets, from `scripts/build_outcomes.py`. Runtime code may not
  read them.
- `wp10_hcdg/adapters/hmm.py`: the only way to import HMM-model code.
- `scripts/audit_clock.py`.

**Results**
- The declared parents of each log clause match what the real WP09 generator uses. Checked on T1 and T4 by changing
  one photo, force sentence or clock value at a time.
- The original WP01 inputs stop at the first "dulled" photo, which would leak the outcome. The overlay does not (D-015).
- 134 passes take their duration from a recording released later. The effect is at most 36 s at a scored query
  (D-016).
- The workpiece clause at a tool's second pass is always "unchanged".

**Problem found and fixed:** the submodule tracks compiled Python files, and a test import rewrote three of them. They
were restored to the pinned versions. Imports now go through the adapter, a test covers it, and the submodule is checked again after
the last test of every run.

**Tests:** 69 passed. They cover 23 kinds of damaged table, five label columns, a rebuild with label files blocked,
changed future data, and independence between tools.

**Gate G0:** schema and label isolation pass. Duplicate evidence and replay are tested in step 8.

**Left for later:** log text (step 7), forecast and threshold records (step 5), folds and the query list (step 3).

**Open**
- Meaning of run and block in the dataset paper (needed by step 7).
- GitHub address of this repository.
