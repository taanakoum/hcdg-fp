# HCDG-FP: rules for working in this repository

Build the design in `docs/handbook/` step by step, following `PLAN.md`. Part I of the handbook decides what is
built first; Part II gives the equations; Part III gives the build order and fixtures. Numbers in the handbook are
hypotheses or targets, never results.

**Starting a new session:** read `PLAN.md`, the newest note in `docs/hcdg/progress/`, and `docs/hcdg/DECISIONS.md`.
Together they give the current state, open questions and next step.

## Working with the owner
- One build step at a time, on a branch named `step-XX-name`. End each step with all tests run, a progress note in
  `docs/hcdg/progress/step-XX.md`, and a check of the result against `PLAN.md`, the original task
  (`docs/hcdg/TASK.md`) and the handbook. Record the outcome in `docs/hcdg/COMPLIANCE.md`.
- The owner asked on 22 December 2026 to continue through all local steps without waiting between them. Stop and ask
  when a gate fails, an action is blocked, or a decision belongs to the owner.
- Lessons are kept as skills in `.claude/skills/`: `hcdg-lessons` (this project) and `hmm-pitfalls` (the earlier one).
  Read them before new work. At the end of each step add repeated or serious mistakes, and correct or delete entries
  that are wrong or no longer needed.
- If the handbook is ambiguous or contradicts itself, ask. Do not choose silently.
- Small commits with plain messages and **no AI attribution**. No force-push, no history rewrites.

## The submodule `external/HMM-model` is read-only
- Never edit, commit to or push it. It stays at the commit in `manifest.json`.
- Reach wp01/wp04/wp05/wp06/wp09 only through `wp10_hcdg/adapters/`. Call its functions, never its entry points
  that write files, because those write inside the submodule.
- Import its code only with `wp10_hcdg.adapters.hmm.module(...)`, which writes nothing. Its `.pyc` files are tracked.
- Import the scoring code; never copy and modify it. Run Python with `-B`.
- The submodule's own CLAUDE.md, hooks, skills and ledger do not apply here and are never copied.

## Leakage and causality
- Labels never reach runtime code. Outcomes live in a separate store that only the evaluator reads.
- Fit every transform, scaler, PCA and calibrator on the fold's training tools only. Split by tool.
- Cache keys include split, upstream digest, preprocessing version and information cutoff. Never normalise over a
  full run and then slice it.
- Changing future labels, images or unreleased clauses must leave earlier forecasts identical. This is a test, run
  on every change.
- Heads never see total exposure, tool ID, lifecycle index or final length. The maintenance log's "pass N,
  cumulative cutting time" sentence is removed before any head sees the text.
- Synthetic text is derived from sensors. It never counts as extra evidence beside its source.

## Splits and selection
- Outer: 10 leave-one-tool-out folds, 9 training tools. Inner: leave-one-tool-out within those 9.
- Select on inner data only, with the predeclared score; the simpler model wins ties. Never select by outer tool,
  seed or outage.
- Outer-test numbers are computed once, in step 10, after predictions are sealed.

## Metrics
- Weight tools equally, per dataset; never pool. Group statistics by physical tool.
- Always report elapsed-life and constant controls, the stored WP09 comparators, the per-tool table, coverage with
  width, and first-passage results separately from mixture forecasts.

## Gates and honesty
- Gates G0-G7 (handbook 13.4) are hard stops: stop, report, propose a simplification. Do not tune around one.
- Exception by the owner, 23 December 2026 (D-043): if G3 fails, diagnose why and test discovery, deep, probabilistic
  and physics-informed variants on one seed, step by step. Inner splits only; write each candidate and its rule in
  `DECISIONS.md` before scoring it, and its result after. The outer tests stay sealed until one final model is fixed.
- Keep the smallest model that passes. Keep failed ablations. If a baseline wins, say where and by how much.
- Never invent or extrapolate a number. Every claim cites the run, config and commit that produced it.
- Tests only get stronger. A bug fix adds a test that fails before it and passes after it.
- `docs/hcdg/DECISIONS.md`, `EXPERIMENTS.md` and `CLAIMS.md` are append-only.

## Compute
- CPU on the laptop in `.venv`. Never install into the cluster's `p14` environment.
- Ruche only if step 9 needs it: no compute on the login node, and the owner reviews every sbatch script first.
