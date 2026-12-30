# Variant A Ruche repair

The review starts at `741767c`. Commit `cf8fd33` captures the edits already present in the Variant A working directory when the repair began. Subsequent commits on `repair/a-v4-ruche-plan` contain the verification changes. The source checkout and the Step 16 evidence remain available at their original revisions.

## Plan coverage

[V4 requirements](requirements.csv) maps all 54 requirements to implementation, controls, tests and evidence. [Inherited requirements](../requirements.csv) contains the 89 earlier requirements. [Arm registry](ARMS.csv) maps each of the 43 named arms to its parent, configuration difference, modules and tests. The 40 new arms have three registered seeds. The earlier designs contribute two runnable controls and one frozen reference.

## Findings from the audit

| Finding | Implemented behavior | Evidence to inspect |
|---|---|---|
| F1 | The stochastic bridge handles zero exposure in backward propagation and uses the specified bounded modulation of the OU log rate. | `process.py`, `v4/memory.py`, `test_a_memory.py` |
| F2 | A4.2 preserves the canonical cell through concatenation and gathering, rebases on a matched draw and continues from its absolute exposure. A zero-duration rollout preserves the state. | `v4/dynamics.py`, `v4/pipeline.py`, `test_a_v4_pipeline.py`, `test_a_v4_paths.py` |
| F3 | Interval and censored event costs use log-space calculations on common paths. Rare intervals retain a finite score and gradient below the former floor. | `v4/objectives.py`, `test_a_v4_objectives.py` |
| F4 | Thinning samples off-diagonal destinations at the rates of the production generator. | `v4/refine.py`, `test_a_v4_studies.py` |
| F5 | The activity audit respects frozen parameters and includes final native tuning, end-to-end readers and rivals. A failed audit fails its job. Metrics include gradients, optimizer updates, perturbations and fresh-process reloads. | `v4/audit.py`, `v4/jobs.py`, `test_a_v4_audit.py`, `test_a_v4_end_to_end.py` |
| F6 | Thirty synthetic runs pair jump and continuous models across five worlds and three cohorts. Registered studies use the configured neural reader. Ground truth includes exact jump times, zero-wear plateaus and smooth fast spells. Reports count false alarms, recovered intervals and interval coverage. | `worlds.py`, `v4/studies.py`, `v4/scoring.py`, `test_a_v4_studies.py` |
| F7 | Failed predictions and failed forecast jobs invalidate the associated tool's primary score and paired comparison. Answered-only results carry a separate label. Rotations retain their identity and tools receive equal weight. | `v4/scoring.py`, `test_a_v4_scoring.py` |
| F8 | An end-to-end copy's stopping rule uses training data outside its held group. Registered readers export training features through independently fitted copies, including the residual baseline, scaler and calibrator. The inherited campaign uses the same exclusion for joint tuning. | `train.py`, `v4/end_to_end.py`, `test_a_readers.py`, `test_a_joint.py`, `test_a_v4_end_to_end.py` |
| F9 | Installation checks package digests, the exact commit, the HMM pin, inputs and final validation. The first Slurm check verifies prerequisites and the post-cache check verifies generated inputs. | `ruche_install.sh`, `v4/cli.py`, `check.sbatch`, `cache.sbatch`, `test_a_jobs.py` |
| F10 | The MPS pilot uses separate trials and measures throughput before choosing a configuration. | `v4/pilot.py`, `test_a_v4_pilot.py` |
| F11 | Rival training saves intermediate optimizer, model and training progress for resume. | `v4/rivals.py`, `test_a_v4_rivals.py` |
| F12 | The CUDA guard checks availability and a positive device count before accessing a device. | `hardware.py`, `run.py`, `v4/cli.py` |
| F13 | The coarse operator uses four width-128 residual blocks and duration-scaled softplus wear increments. Independent training freezes the fine dynamics. The joint comparison uses detached fine targets. | `v4/objectives.py`, `v4/studies.py`, `test_a_v4_studies.py` |
| F14 | The campaign uses the historical 40 fold/tool rotations for every new arm and seed. The 90-pair setting is available. The historical ten-pair V3.1 configuration is preserved. | `run.py`, `v4/jobs.py`, `registered.yaml`, `compare_earlier.py` |
| F15 | Per-regime exports count time at risk, observed grid exits and their ratio in ks per exit. Right-censored intervals contribute time. An unobserved short regime excursion inside a solver step cannot be identified from these diagnostics. | `v4/paths.py`, `v4/pipeline.py`, `test_a_v4_paths.py` |

## Release checks and scope

The 40-rotation V4 graph has 1,152 upstream rows, 14,850 first-tier rows and 18,960 second-tier rows. The inherited graph has 7,858 rows. These totals describe the registered workload. The historical report preserves both the 16-pass wear error in µm and the remaining-life error in cutting seconds.

The inherited scorer averages complete rotations within each tool. Its decision analysis evaluates consecutive alarms separately for each seed and fold, then weights the tools equally. V4 requires the registered fold, tool and seed combinations and successful activity audits before assigning the empirical evaluation status.

The local release rehearsal uses the raw archive, 13 registered encoder files, a pinned HMM bundle and a separate Variant A checkout. The installer uses the existing local Python environment for this rehearsal. The cluster builds its Linux environment and generated feature caches in its own state directory. Validation of the native Ruche environment, V100/A100 pilot measurements and empirical arm comparisons require cluster execution. Confirmation requires newly measured tools. Only cross-tool transfer is supported by the single development domain.

### Revision-specific evidence

| Revision or report | Observed result |
|---|---|
| `284784a` | A clean-clone synthetic A4.3 run completed all 13 jobs and wrote 45 score files. |
| `14f2fe9` | Offline installation, CUDA pre-cache validation with the packaged inputs, and the submission dry run passed locally. The two-arm synthetic rehearsal completed 12 of 16 jobs before it was stopped for laptop resource pressure. |
| Local verification reports | `repair-root.xml` records 337 passes. `repair-exclusions.xml` records the held-label mutation check. `repair-neural-study.xml` records two trained synthetic checks. `repair-report-final.xml` records 13 reporting checks. These reports come from the repair sequence. |
| `b74ea0c` | Adds rotation-aware reporting and activity probes for sparse reader inputs. The earlier rehearsal package pins `14f2fe9`. Verification of the updated end-to-end route and packaging of the updated branch are pending. |
