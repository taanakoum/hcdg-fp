# Step 1: manifest, label audit and meaning of B

**Built**
- `manifest.json` from `scripts/build_manifest.py`: checksums, units, extraction rules, licences, missing inputs.
- `wp10_hcdg/adapters/`: `source` for label-free inputs, `outcomes` for readings and endpoints, kept apart.
- `scripts/audit_wear_lags.py`, `scripts/audit_units.py`, `scripts/plot_wear_units.py`.
- `docs/hcdg/data_dictionary.md`.

**Results**
- 1,539 raw files match the publisher's checksums. DINOv2-S and Qwen3 match WP09's pins. Mantis is not downloaded;
  only step 9 needs it.
- The lag table of handbook I.1 is reproduced in full.
- B is a persistent location on the tool. A B offset lowers held-out-run wear error from 14.1 to 12.7 µm.

**Tests:** 24 passed. They include damaged labels, altered bytes, missing files, planted and absent unit effects,
and a check that label-free code cannot load outcomes.

**Gate G0:** the data part passes. The causality and duplicate-evidence parts are tested in steps 2, 3 and 8.

**Open**
- Edge or position along an edge: needs the dataset paper or its authors.
- Incomplete clocks for T1, T2 and T4 (D-014).
- GitHub address of this repository.
