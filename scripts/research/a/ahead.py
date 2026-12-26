"""Fit the wear process of every row of a job list on the processor, last row first, so that a GPU job that works from the front finds it done.

    python -B scripts/research/a/ahead.py --manifest primary.jsonl [--threads 2]

The stages and their keys are those of the runner; a stage that exists is only loaded.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from p14_common import manifests  # noqa: E402
from wp12_research import run  # noqa: E402
from wp12_research import train as tr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--config", default=str(ROOT / "configs/research/a/full.yaml"))
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    config, (names, _) = run.read_config(a.config), run.beside(a.config)
    w = run.world(config["dataset"])
    store, labels, seen = w.store(), w.labels(), set()
    for row in reversed(manifests.read_rows(a.manifest)):
        c, scope = run.settings(config, names[row.candidate], "cpu"), run.scope_of(row.scope)
        key = (scope.digest, row.seed, manifests.digest([c["process"], c["data"]]))
        if key in seen:
            continue
        seen.add(key)
        data = tr.TrainingData(scope, config["dataset"], w.records, w.links, w.registry, store, labels, c["data"]["limit"])
        tr.fit_dynamic_stages(scope, data, c, row.seed, tr.Stages(run.state() / "checkpoints", row.code), lambda m, r=row: print(r.candidate, scope.predict[0].name, r.seed, m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
