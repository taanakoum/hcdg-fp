"""Build data/outcomes/*.parquet: raw wear readings, endpoints and registered targets. Never read by runtime code.

    .venv/Scripts/python.exe -B -m scripts.build_outcomes
"""

from wp10_hcdg.adapters import outcomes


def main():
    tables = outcomes.build_store()
    outcomes.STORE.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        outcomes.contracts.write(outcomes.STORE / f"{name}.parquet", rows, outcomes.SCHEMAS[name])
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
