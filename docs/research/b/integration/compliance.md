# For `docs/hcdg/COMPLIANCE.md` (append)

| Requirement | Evidence |
|---|---|
| Track B runs without the other track, contains no scheduler and imports without the foundation until it is used | `test_b_run.py::test_the_package_imports_without_the_foundation_and_without_the_other_track` |
| labels not in runtime; forecasts sealed before an outcome is read | `test_b_training.py::test_forecasts_pass_the_wall_and_are_scored_after_sealing`, `::test_labels_of_other_assets_never_enter_a_fit`; in the job files `seal` and `score` are processes of their own |
| a teacher never labels an asset it was trained on | `test_b_training.py::test_a_teacher_that_knew_the_asset_is_refused` |
| future payloads, labels and clauses change no earlier forecast | `test_b_views.py::test_the_future_cannot_change_an_earlier_forecast`, `::test_eight_views_equal_a_replay_without_the_recordings` |
| clauses generated from a recording are no extra evidence | `test_b_views.py::test_a_lost_feed_leaves_the_clause_and_a_missing_recording_does_not`, `::test_removing_a_recording_removes_what_was_derived_from_it` |
| import paths change in the adapter only | `tests/test_repository.py`, and `test_b_run.py::test_scripts_and_tests_of_this_track_change_no_import_path` |
| protected files unchanged | 284 files, digest `1e21d59a...` before and after, in the branch and in the owner's checkout |
| V5: the same rules for the larger network | `v5/test_b_v5_network.py::test_every_view_of_a_batch_equals_a_replay_of_its_own`, `::test_the_future_cannot_change_an_earlier_forecast_and_no_label_is_read`; `v5/test_b_v5_campaign.py::test_no_teacher_knows_what_its_fold_holds_out`; `v5/test_b_v5_transfer.py` for labels of a new data set |

The full list has 61 rows: `docs/research/b/requirements.csv`. V5 has its own: `docs/research/b/v5/requirements.csv`.
