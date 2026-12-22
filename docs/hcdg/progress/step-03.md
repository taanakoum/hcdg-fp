# Step 3: tool splits and scored queries

**Built**
- `data/folds.json`: 10 outer folds with 9 training tools each, and 9 inner splits per fold (90 in total).
- `data/outcomes/queries.parquet`: frozen scored queries for six endpoint definitions. The primary list has 357.
- `wp10_hcdg/train.py`: `Split`, which hands every fit only the rows of its allowed tools.

**Results**
- The outer folds are WP09's registered ones. 40 of the 90 inner splits have stored WP09 forecasts to pair with.
- All 155 unscored pass ends lie at or after the tool's 110 µm endpoint.

**Checked against `PLAN.md`, step 3:** `folds.json`, the frozen query list, split tests and exactly 357 queries are all
in place. The query list sits with the outcomes, because it reveals the endpoint (D-017).

**Tests:** 78 in total.
