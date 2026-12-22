"""Build data/folds.json (tool splits, no labels) and data/outcomes/queries.parquet (frozen scored queries).

    .venv/Scripts/python.exe -B -m scripts.build_folds

Outer splits are WP09's registered leave-one-tool-out folds. Inner splits leave out each of the 9 training tools in
turn. `registered_inner` lists the four validation tools per fold for which stored WP09 forecasts exist.
"""

import json

from wp10_hcdg import contracts
from wp10_hcdg.adapters import outcomes, source

OUT = source.ROOT / "data/folds.json"


def name(tool):
    return f"nonastreda/{tool}"


def build():
    folds = []
    for f in source.read_verified(*source.overlay_spec("folds.json"))["content"]:
        train = sorted(f["train"], key=source.tool_order)
        (test,) = f["test"]
        folds.append(dict(
            fold=f["fold"], test=name(test), train=[name(t) for t in train],
            inner=[dict(validation=name(v), fit=[name(t) for t in train if t != v]) for v in train],
            registered_inner=[name(v) for r in f["inner"] for v in r["validation"]]))
    return dict(protocol="nonastreda-loto-v1", source_sha256=source.overlay_spec("folds.json")[1],
                level="physical tool", folds=folds)


def main():
    OUT.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8", newline="\n")
    rows = outcomes.build_queries()
    contracts.write(outcomes.STORE / "queries.parquet", rows, outcomes.SCHEMAS["queries"])
    print({p: sum(r["protocol"] == p for r in rows) for p in sorted({r["protocol"] for r in rows})})


if __name__ == "__main__":
    main()
