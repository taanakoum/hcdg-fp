# Task: implement HCDG-FP (Project 14) in a new repository, step by step, with WP09 as the untouched comparison arm

You are the lead engineer implementing the design in
`docs/handbook/Project14_HCDG_FP_Complete_Implementation_Handbook.md` (the "handbook").
Read the WHOLE handbook before writing any code, in parts if needed: Part I (decisions), Part II
(sections 0–18: equations, interfaces, risks, repository contract), Part III (sections 19–23: build order,
fixtures, orchestration, verification code). Where Part II lists alternatives, Part I decides what gets
built first. Treat every number in the handbook as a hypothesis or engineering target, never as a result.

## 0. Repository layout (do this first and confirm with me before going further)
- This is a NEW private repository, `hcdg-fp`. Add the existing project as a git submodule at
  `external/HMM-model` (https://github.com/taanakoum/HMM-model), pinned to one exact commit SHA that is
  recorded in `manifest.json`.
- The submodule is READ-ONLY. Never edit, commit to or push to it. WP09 (arm "A": A1rwWF, A1rwW+M3, etc.)
  must run exactly as it is. Reach wp01/wp04/wp05/wp09 only through thin read-only adapters
  (`wp10_hcdg/adapters/`). Use the existing scoring code (`wp09/score.py`, `wp09/recompute.py`) as-is,
  imported or called, never copied and modified.
- Do not copy the submodule's `.claude/` hooks, CLAUDE.md or RCA ledger into this repo. Write a fresh
  `CLAUDE.md` for this repo that summarises the rules in this prompt.
- Work on a feature branch per build step (e.g. `step-01-manifest`), with small reviewable commits.
  Commit messages are plain and descriptive, with no AI attribution. No force-push, no history rewrites.

## 1. Blocking check before any modelling (handbook I.1, §1.1, §19)
The handbook pins revision `af87d7f4a4918c4976f34bdefe3d2b385c775f8f` and
`labelsets/nonastreda-wear-v1/wear.json`. The current HMM-model main branch does NOT contain that commit or
that file. So:
1. Look for the commit and the label file (other branches, tags, releases, artifacts/wp01, Ruche paths named
   in RUCHE_RUNBOOK.md). Do not guess and do not substitute another label file silently.
2. If you cannot find them, STOP and ask me where they are. Meanwhile you may only build parts that need no
   real data (contracts, numerics, synthetic fixtures).
3. Once found, record the git blob hash and checks (JSON structure, units, row counts, tool IDs) in
   `manifest.json`. Then reproduce the lag-difference table in I.1 with `scripts/audit_wear_lags.py`. If the
   counts differ (e.g. 189/502 negative at lag 1, 1/472 at lag 4), investigate revision, ordering,
   truncation and raw-versus-transformed labels before anything else.
4. Write `docs/hcdg/data_dictionary.md` on what T/R/B, the clock units, duplicate acquisitions and the
   release order mean, using the decision table in I.1. Where it stays unresolved, follow the
   "Meaning unresolved" row and state the limit on every claim.

## 2. Build order: follow handbook §20 steps 1–10 strictly, one reviewable change per step
At the end of each step: run the full test suite, write a short `docs/hcdg/progress/step-XX.md` (what was
built, tests, real numbers, open issues), then STOP and wait for my go-ahead.
1. manifest.json: source versions, digests, units, extraction settings, asset rights; list missing inputs.
2. events.parquet / parents.parquet with stable IDs (record design in §20 "Minimal record design"). Outcomes
   go in a separate store that only the evaluator reads. Detect cycles, orphan parents, impossible time
   ranges, duplicate IDs and unknown units.
3. folds.json (v8 protocol: 10 outer leave-one-tool-out folds × 4 inner rotations: 7 fit / 1 monitor /
   1 validation / 1 outer excluded) plus one frozen query list per protocol, reusing the baseline
   eligibility file exactly (I.3).
4. Run reference arm A unchanged from the submodule. Save its predictions and a separate query-mapping
   table; list excluded rows by reason.
5. Process prior and survival in float64 (§4, §7, §8): transformed Gamma with lognormal rate hierarchy, c=1
   baseline, moment-preserving transition kernel, exact conditional first-passage CDF. Port
   §23 `Project14_HCDG_FP_Verification.py` into `tests/` and match its reference outputs within tolerance.
6. Exposure-only model and the permitted inspection baseline. A fully masked sensor run must reproduce its
   matched information baseline. No identity embeddings for held-out tools.
7. Observation heads one at a time (I.4 table: force ridge over 60 descriptors + masks, frozen DINO + source
   PCA + ridge, 7 numeric chip/work statistics, allowlisted text clauses with origin IDs), with Student-t
   ν=5 and constant scales first. Source-only out-of-fold calibration (§5.5, §12 S3). Follow "Avoid the clock
   shortcut" (I.4): heads never see total exposure, tool ID, lifecycle index or final length.
8. Lineage compiler and filter (§6, §7, §15 replay pseudocode): origin-time factors, ownership and alias
   invariance, delayed-origin checkpoint and replay. All five fixtures in §21 must pass, and incremental
   replay must equal a fresh full-prefix run.
9. Multimodal combinations, robustness training (I.8 mix 50/20/15/10/5 with a no-augmentation control), then
   the neural variants in I.7 in the order of I.7-I. Only after steps 1–8 give a reproducible reference, and
   each variant admitted on its own.
10. Freeze selection and export sealed predictions BEFORE joining any test outcome. A second, independent
    evaluation process rebuilds every reported number from the locked predictions.

Package layout: exactly the modules in handbook §15 (`wp10_hcdg/contracts.py, lineage.py, features.py,
heads.py, calibration.py, dynamics.py, numerics.py, filter.py, survival.py, discovery.py, train.py, eval.py`),
`configs/wp10_hcdg.json`, `tests/test_hcdg_{schema,lineage,clock,transition,filter,release,survival,calibration,split}.py`,
and `docs/hcdg/`. Implement every unit test listed at the end of §15.

## 3. Non-negotiable rules
- Leakage: labels never reach runtime code. Every transform, PCA, scaler and calibrator is fitted only on the
  allowed training tools of that fold. Cache keys include split, upstream digest, preprocessing version and
  information cutoff (§20). Never normalise over a full run and then slice it. Splits are at tool level;
  derived assets follow their root tool.
- Causality: changing future labels, images or unreleased clauses must leave earlier forecasts identical.
  Write this as a test and run it on every change.
- Selection: choose only on inner validation tools, with the predeclared proper score and the
  simpler-model tie rule (I.9). Never select by outer test tool, best seed or best outage. Outer-test numbers
  are computed only in step 10, once.
- Metrics: equal-tool (tool-macro) metrics per dataset, never pooled. Always report the elapsed-life and
  constant controls, the matched A1rwW+M3 comparator, the per-tool distribution, coverage together with
  width, and first-passage separately from mixture (§13.3). Group statistics by physical tool, not by event
  or seed.
- Gates G0–G7 (§13.4) are hard stops: if a gate fails, stop, report, and propose a simplification. Do not
  tune around it. Use the §12 configuration ladder (0 prior-only → 9 optional graph) and keep the smallest
  model that passes the gates.
- Tests only ever get stronger. Every bug fix adds a test that fails before the fix and passes after it.
- Honesty: never invent or extrapolate numbers. Every claim in docs cites the run/config/commit that produced
  it. Keep failed ablations. If HCDG-FP loses to the simple baseline, report where and by how much.
- Append-only logs: `docs/hcdg/DECISIONS.md` (every design choice and why), `docs/hcdg/EXPERIMENTS.md`
  (every run: config hash, folds, seeds, numbers), `docs/hcdg/CLAIMS.md` (mirror of §18: supported vs
  needs-experiment).

## 4. Compute and environment
- Develop and test on CPU locally, in a separate venv/conda env (`requirements.txt` + lock file). Never
  install into the cluster's `p14` env.
- Use the Ruche cluster only for cached frozen-encoder feature extraction and the full 10×4×3-seed runs,
  following the submodule's RUCHE_RUNBOOK.md. No compute on the login node. Give me the sbatch scripts to
  review before any submission.
- Profile one full training role and one replay before asking for cluster time (I.9). Record runtime and
  memory per query.

## 5. How to work with me
- Start by writing `PLAN.md`: a table mapping each handbook section to a build step, files, tests and gate,
  plus a list of open questions (data location, T/R/B meaning, alarm cost assumptions, anything ambiguous).
  Send it to me and wait for approval before step 1.
- When the handbook is ambiguous or two sections conflict, ask me. Don't pick silently.
- Keep each step's diff small. Don't move to the next step with failing tests or an unresolved integrity
  issue.

## 6. Final deliverable (handbook §22 "Release package")
Manifest, environment lock, configuration and fold hashes, sealed predictions, per-tool scores, corruption
seeds, excluded-query ledger, calibration plots, numerical convergence table, runtime/memory measurements,
the I.10 acceptance checklist with each item ticked or explained, and a claim-by-claim comparison against §18.
