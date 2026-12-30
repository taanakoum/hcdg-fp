"""Signed error of the forecast life against exposure, one panel per tool (V3.1, E3). Reads the scored tables only; no model and no outcome store.

    python -B -m scripts.research.a.figures [--decisions docs/research/a/results/nonastreda-decisions.json] [--out docs/research/a/results]
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

SERIES = (("full", "full model", "#257de0"), ("level_only", "damage only (control)", "#f47230"))
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"


def curves(tables, scenario="natural"):
    """{tool: {candidate: {seed: [n, 2] exposure in ks and signed error in s}}}."""
    out = {}
    for name, *_ in SERIES:
        for key, points in tables.get(name, {}).get(scenario, {}).get("signed_error", {}).items():
            tool, seed, fold = re.fullmatch(r"(.+) seed (\d+)(?: fold (\d+))?", key).groups()
            history = (int(seed), int(fold)) if fold is not None else int(seed)
            out.setdefault(tool.split("/")[-1], {}).setdefault(name, {})[history] = np.array(sorted(points), float).reshape(-1, 2) * [1e-3, 1.0]
    return out


def draw(data, where):
    import matplotlib
    matplotlib.use("svg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "svg.fonttype": "none", "svg.hashsalt": "p14-a", "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    tools = sorted(data, key=lambda t: int(re.sub(r"\D", "", t) or 0))
    across = min(5, len(tools))
    down = -(-len(tools) // across)
    fig, axes = plt.subplots(down, across, figsize=(2.15 * across + 0.6, 1.9 * down + 1.0), sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax, tool in zip(axes.flat, tools):
        ax.axhline(0, color=SOFT, lw=0.8, zorder=1)
        for name, _, colour in SERIES:
            for v in data[tool].get(name, {}).values():
                ax.plot(v[:, 0], v[:, 1], color=colour, lw=1.4, alpha=0.75, zorder=3 if name == "full" else 2, solid_capstyle="round")
        ax.set_title(tool, loc="left", fontsize=10, color=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
    for ax in list(axes.flat)[len(tools):]:
        ax.set_visible(False)
    fig.supxlabel("Cutting time so far, 1000 s", fontsize=9, color=SOFT)
    fig.supylabel("Forecast minus registered remaining life, s", fontsize=9, color=SOFT)
    seeds = max(len({key[0] if isinstance(key, tuple) else key for key in v}) for t in data.values() for v in t.values())
    shown = [s for s in SERIES if any(s[0] in t for t in data.values())]
    fig.legend([plt.Line2D([], [], color=c, lw=2) for *_, c in shown], [f"{label}, {seeds} seed{'s' * (seeds > 1)}" for _, label, _ in shown], loc="outside upper left", ncols=2, frameon=False, fontsize=9)
    fig.savefig(where, metadata=dict(Date=None))
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--decisions", default="docs/research/a/results/nonastreda-decisions.json")
    p.add_argument("--out", default="docs/research/a/results")
    a = p.parse_args(argv)
    data = curves(json.loads(Path(a.decisions).read_text(encoding="utf-8"))["tables"])
    if not data:
        raise SystemExit("no scored forecasts in this file")
    where = Path(a.out) / "signed-errors.svg"
    draw(data, where)
    print(where, len(data), "tools")


if __name__ == "__main__":
    main()
