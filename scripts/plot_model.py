"""Figure for docs/hcdg/MODEL.md: the sealed outer forecasts over each tool's life, against what happened.

    .venv/Scripts/python.exe -B -m scripts.plot_model

It shows stored forecasts and outcomes that step 10 has already scored; it computes no new score.
"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.build_release import COLOURS, GRID, INK, MUTED  # noqa: E402
from scripts.predict_outer import OUT  # noqa: E402
from scripts.run_heads import RESULTS  # noqa: E402
from wp10_hcdg import eval as ev  # noqa: E402
from wp10_hcdg.adapters import source  # noqa: E402

if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9})
    sealed = {d["tool"]: d for d in ev.sealed(OUT).values()}
    scores = json.loads((RESULTS / "step-10-outer.json").read_text(encoding="utf-8"))["models"]["final"]["per_tool"]
    truth = ev.truth()
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.4), dpi=160, sharex=True, sharey=True)
    for ax, tool in zip(axes.flat, sorted(sealed, key=lambda t: int(t.rsplit("T", 1)[1]))):
        d, y = sealed[tool], truth[tool]
        f = d["models"]["final"]
        at = [i for i, e in enumerate(f["events"]) if e in y]  # queries before the limit
        s = np.array(d["exposure_s"])[at] / 1000
        left, mean, lo, hi = (np.array(v)[at] / 1000 for v in ([y.get(e, np.nan) for e in f["events"]], f["mean"], f["lo"], f["hi"]))
        ax.fill_between(s, lo, hi, color=COLOURS["final"], alpha=0.18, lw=0, label="90% interval")
        ax.plot(s, mean, color=COLOURS["final"], lw=2, label="forecast (mean)")
        ax.plot(s, left, color=INK, lw=1.5, ls=(0, (4, 3)), label="what happened")
        ax.set_title(f"{tool.rsplit('/', 1)[1]}: error {scores[tool]['mae']:.0f} s, covered {100 * scores[tool]['coverage90']:.0f}%", loc="left", color=INK, fontsize=9)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_ylim(0, 6)
        ax.set_xlim(0, 5.4)
    fig.supxlabel("Cutting time so far (1,000 s)", color=MUTED, fontsize=9)
    fig.supylabel("Remaining life to 110 µm (1,000 s)", color=MUTED, fontsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, labelcolor=MUTED, loc="upper right", ncol=3)
    fig.suptitle("Outer tests: each tool forecast by a model trained on the other nine", x=0.012, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(source.ROOT / "docs/hcdg/model_forecasts.png", facecolor="white")
