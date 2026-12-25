"""How small may the passing error of a sensor reading be? Decided on the training tools of one development split.

    python -B scripts/research/a/choose_floor.py --manifest <job list> --row 4 [--device cuda]

The eight training tools are left out of the law two at a time (their readings already come from readers that have not seen them). For every
floor the filter reads the sensors of the tools left out, without any measured wear, and is scored by the log density of the measured wear at
every pass. The largest mean over tools wins; among floors within one standard error of the best, the largest floor, because a floor that is
too small makes a new tool overconfident. The tool to forecast and the sealed tool of the split are not touched. The wear process has seen all
eight tools; that is the same for every floor. Writes docs/research/a/results/choice-floor.json.
"""

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from p14_common import manifests  # noqa: E402
from wp12_research import run, studies  # noqa: E402
from wp12_research import train as tr  # noqa: E402
from wp12_research.evaluate import contexts  # noqa: E402
from wp12_research.observations import Proxies, build_timeline  # noqa: E402
from wp12_research.process import Noise  # noqa: E402
from wp12_research.smc import Filter, Settings, joined, log_grade  # noqa: E402

FLOORS, STEPS, RUNS = (0.05, 0.1, 0.2, 0.3, 0.4), 50, 3


def wear_scores(data, prox, process, law, graph, baseline, t, settings):
    """(mean log density of the measured wear given the sensors so far, spread between runs of the posterior mean in um)."""
    with torch.no_grad():
        lo, hi = contexts(graph, [data.events[t]], [prox[t]], data.scaler, law.scale.numpy())
        tl, e = build_timeline([data.events[t]], [prox[t]], lo, hi), data.events[t]
        score, means = [], []
        for k in range(RUNS):
            r, row, m = Filter(process, law, settings=settings, baseline=baseline).run(tl, Noise(k, stage="floor", tool=t)), [], []
            for g, y in zip(e.passes, data.wear[t]):
                if np.isfinite(y) and int(g) in r.early:
                    x, lw = r.early[int(g)]
                    W = joined(x, 1).W
                    row.append(float(torch.logsumexp(lw + log_grade(torch.full((1, 1), float(y), dtype=W.dtype), W, data.sigma), -1)))
                    m.append(float((torch.exp(lw) * W).sum()))
            score.append(np.mean(row)), means.append(m)
    return float(np.mean(score)), float(np.std(means, axis=0, ddof=1).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--row", type=int, required=True)
    p.add_argument("--candidate")
    p.add_argument("--config", default=str(ROOT / "configs/research/a/full.yaml"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--require-cuda", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    config, row = run.read_config(a.config), studies.one_row(a)
    c = run.settings(config, {}, a.device)
    w = run.world(config["dataset"])
    store, scope = w.store(), run.scope_of(row.scope)
    data = tr.TrainingData(scope, config["dataset"], w.records, w.links, w.registry, store, w.labels())
    stages = tr.Stages(run.state() / "checkpoints", row.code)
    dyn, d_dyn, stage, _ = tr.fit_dynamic_stages(scope, data, c, row.seed, stages, print)
    rd, _ = stage("reader", [scope.digest, row.seed, store.digest, tr.identity(c)["reader"], data.sigma], lambda: tr.fit_reader(data, c["reader"], row.seed))
    prox = [Proxies(*(rd[k][e.asset] for k in ("z", "sd", "vector"))) for e in data.events]
    process, T = tr.process_of(dyn).requires_grad_(False), len(data.assets)
    paths = tr.reference_paths(data, process, data.sigma, row.seed, c["law"]["paths"])
    settings, table = Settings(**c["filter"]), {}
    for floor in FLOORS:
        t0, wear, spread = time.time(), {}, {}
        for k in range(0, T, 2):
            held = [k, k + 1]
            s = dict(c["law"], floor=floor)
            law, graph, *_ = tr.train_law(data, prox, process, rd["baseline"], paths, s, row.seed, STEPS, [t for t in range(T) if t not in held])
            law, graph = law.eval().requires_grad_(False), graph.cpu().eval().requires_grad_(False)
            for t in held:
                n = data.assets[t].name.split("/")[-1]
                wear[n], spread[n] = wear_scores(data, prox, process, law, graph, rd["baseline"], t, settings)
        v = np.array(list(wear.values()))
        table[str(floor)] = dict(mean=float(v.mean()), per_tool=wear, spread_between_runs_um=spread, seconds=round(time.time() - t0))
        print(floor, table[str(floor)], flush=True)
    best = max(table, key=lambda f: table[f]["mean"])
    gap = {f: np.array([table[best]["per_tool"][n] - table[f]["per_tool"][n] for n in table[f]["per_tool"]]) for f in table}
    near = [f for f in table if gap[f].mean() <= gap[f].std(ddof=1) / math.sqrt(T)]
    body = dict(scope="training tools of the split of fold %d; measured wear of tools left out of the law" % row.scope["fold"], tools=[x.name for x in data.assets], score="mean log density of the measured wear, larger is better",
                floors=table, best=best, chosen=max(near, key=float), rule="largest floor within one standard error of the best, paired over tools", settings=dict(steps=STEPS, runs=RUNS, filter=dataclasses.asdict(settings)),
                code=manifests.code_state(ROOT))
    manifests.write_atomic(ROOT / "docs/research/a/results/choice-floor.json", json.dumps(body, indent=1, default=float) + "\n")
    print("best", best, "chosen", body["chosen"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
