"""Write configs/wp10_hcdg.json: everything that defines the final model, taken from the inner results (step 9).

    .venv/Scripts/python.exe -B -m scripts.freeze

The file names no outcome of any tool. tests/test_step10_config.py checks that it matches the code and the results.
"""

import json
from dataclasses import asdict

from scripts.run_combinations import EXTRA
from scripts.run_heads import RESULTS
from scripts.run_final import DIRECT
from scripts.run_life import FORCE
from scripts.run_robustness import chosen, fallbacks
from wp10_hcdg import calibration, dynamics, train
from wp10_hcdg import eval as ev
from wp10_hcdg.adapters import source

TARGET = source.ROOT / "configs/wp10_hcdg.json"


def build():
    ladder = json.loads((RESULTS / "step-09-final.json").read_text(encoding="utf-8"))["chosen_by_fold"]
    heads, folds = {}, {}
    for fold, (spec, clock) in sorted(chosen().items()):
        mine = [*fallbacks(spec), *([EXTRA["tool photo"]] if ladder[str(fold)] == "final" else [])]
        life = [] if ladder[str(fold)] == "main" else [FORCE]
        for h in mine + life:
            if heads.setdefault(h.name, h) != h:
                raise ValueError(f"two different heads are called {h.name}")
        folds[str(fold)] = dict(clock=clock, heads=[h.name for h in mine], life=life[0].name if life else None)
    grid = dynamics.grid(1.0)
    config = dict(
        model="HCDG-FP", decided_in="docs/hcdg/DECISIONS.md, D-022 to D-079",
        process=dict(grade_rows="all passes", clocks=train.CLOCKS, dispersions=train.KAPPAS, noises_um=train.NOISES,
                     grid=dict(spacing_um=grid.spacing, top_um=grid.top, rates=len(grid.rates))),
        folds=folds, heads={n: asdict(h) for n, h in sorted(heads.items())}, comparators={"direct regression": asdict(DIRECT)},
        calibration=dict(error_nodes=len(calibration.NODES), degrees_of_freedom=5.0, discount="(1 - r) / (1 + r)",
                         guard="readings beyond the largest leverage of a left-out fit-tool row are masked"),
        score=dict(primary=ev.PRIMARY, bin_s=ev.BIN, last_edge_s=float(ev.BIN_EDGES[-1]), floor=ev.FLOOR, other_limits_um=[90.0, 130.0],
                   tolerance_nats=train.TOLERANCE),
        seeds="none; every fit is deterministic",
        splits=dict(outer="leave one tool out, 9 fit tools", inner="leave one of those 9 out", folds_file="data/folds.json"))
    return json.loads(json.dumps(config))


if __name__ == "__main__":
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8", newline="\n")
    for fold, v in build()["folds"].items():
        print(fold, v)
