"""How much of a forecast is chance of the filter, for several ways to spend the same work (F2; addition 16 of the protocol).

One fitted row is forecast again with several random streams for every setting of (cells, particles in each). The script reads the sensors
of the tool to forecast and no outcome. It reports the spread between streams of the 300 and 600 s risks, of the median life and of the
wear estimate at each query, and how far their mean is from the mean of the largest setting.

    python -B scripts/research/a/filter_noise.py --manifest JOBS --row 4 [--threads 3]
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from wp12_research import run, studies  # noqa: E402

SETTINGS = ((30, 256), (60, 128), (15, 512), (60, 256), (30, 512), (120, 128), (60, 512))  # the last one is the reference
STREAMS = 4


def describe(points, reference):
    """points [stream, query, value] with values risk 300, risk 600, median, restricted mean, wear; reference [query, value]."""
    sd, off = points.std(0, ddof=1), np.abs(points.mean(0) - reference)
    both = lambda a: a[:, :2].max(1)
    two = lambda v: dict(mean=float(np.nanmean(v)), p95=float(np.nanquantile(v, 0.95)))
    return dict(risk_sd=two(both(sd)), median_sd_s=two(sd[:, 2]), wear_sd_um=two(sd[:, 4]), risk_offset=two(both(off)), median_offset_s=two(off[:, 2]),
                per_query=dict(median_s=points[..., 2].mean(0).round(1).tolist(), median_sd_s=sd[:, 2].round(1).tolist(), risk_600=points[..., 1].mean(0).round(4).tolist(),
                               risk_600_sd=sd[:, 1].round(4).tolist(), wear_um=points[..., 4].mean(0).round(1).tolist(), wear_sd_um=sd[:, 4].round(2).tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--row", type=int, required=True)
    p.add_argument("--config", default=str(ROOT / "configs/research/a/full.yaml"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--every", type=int, default=5, help="ask at every n-th pass")
    a = p.parse_args()
    a.candidate = None
    torch.set_num_threads(a.threads)
    config, row = run.read_config(a.config), studies.one_row(a)
    model, store, _ = run.fitted(row, config, run.beside(a.config)[0], "cpu", strict=True)
    runs = {}
    for cells, particles in SETTINGS:
        start = time.perf_counter()
        runs[cells, particles] = (np.stack([studies.forecast_points(model, store, row, config, every=a.every, nodes=cells, particles=particles, noise=k)[0] for k in range(STREAMS)]),
                                  (time.perf_counter() - start) / STREAMS)
        print(cells, particles, round(runs[cells, particles][1], 1), "s per stream", flush=True)
    reference = runs[SETTINGS[-1]][0].mean(0)
    table = [dict(cells=c, particles=n, states=c * n, seconds=round(t, 1), **describe(x, reference)) for (c, n), (x, t) in runs.items()]
    for t in table:
        print({k: v for k, v in t.items() if k != "per_query"}, flush=True)
    studies.save(f"filter-noise-{row.run_id}", dict(row=row.run_id, asset=row.scope["predict"][0][1], streams=STREAMS, queries=int(reference.shape[0]), settings=table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
