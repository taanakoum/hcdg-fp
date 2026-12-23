"""Could the gain from force on total life be chance? Force recordings are exchanged between tools and all fits repeated.

    .venv/Scripts/python.exe -B -m scripts.check_life_permutation [number of permutations]

Each tool receives another tool's force at the nearest exposure (a random derangement of the ten tools), in training and
in forecasting. Writes docs/hcdg/results/step-09-life-permutation.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.diagnose_gate import collect
from scripts.run_heads import RESULTS
from scripts.run_life import FORCE
from wp10_hcdg import eval as ev
from wp10_hcdg import train

ROWS = train.head_rows


def score(seed):
    """Equal-tool scores of the main model with exchanged force; seed None keeps the real force."""
    done, y, splits = collect(1) if score.done is None else score.done, ev.truth(), train.splits("inner")
    score.done = done
    tools = sorted(y)
    if seed is None:
        train.head_rows = ROWS
        donor = dict(zip(tools, tools))
    else:
        rng, perm = np.random.default_rng(seed), None
        while perm is None or any(a == b for a, b in zip(tools, perm)):
            perm = [str(t) for t in rng.permutation(tools)]
        donor = dict(zip(tools, perm))

        def exchanged(spec, tool, store=None):
            a, b = (np.array(train.pass_ends(t)[1]) for t in (tool, donor[tool]))
            near = abs(a[:, None] - b[None]).argmin(axis=1)
            blocks, valid, *_ = ROWS(spec, donor[tool], store)
            return ([x[near] for x in blocks], valid[near], *ROWS(spec, tool, store)[2:])
        train.head_rows = exchanged
    train._life_ridge.cache_clear(), train.fit_life.cache_clear()
    f = {(s.fold, s.predict): train.add_life(done[s.predict][s.fold]["model"], s.fit, s.predict, FORCE) for s in splits}
    r = ev.evaluate(f)
    train.head_rows = ROWS
    return dict(seed=seed, donor=donor, mae=r["mae"], log_score=r["log_score"])


score.done = None

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    collect(2)
    with ProcessPoolExecutor(3) as pool:
        real, *null = pool.map(score, [None, *range(n)])
    out = dict(real=real, permutations=n, null=null)
    for m in ("mae", "log_score"):
        v = np.array([r[m] for r in null])
        out[m] = dict(real=real[m], null_quantiles={str(q): float(np.quantile(v, q)) for q in (0, 0.05, 0.5, 0.95)},
                      p_value=float((1 + (v <= real[m]).sum()) / (n + 1)))
        print(m, out[m])
    (RESULTS / "step-09-life-permutation.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
