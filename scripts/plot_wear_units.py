"""Raw wear readings of every tool against cutting time, one line per B.

    .venv/Scripts/python.exe -B -m scripts.plot_wear_units
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from wp10_hcdg.adapters import outcomes, source  # noqa: E402

OUT = source.ROOT / "docs/hcdg/audits/wear_by_unit.png"
STYLE = {1: ("#2a78d6", "o"), 2: ("#eb6834", "s"), 3: ("#1baf7a", "^"), 4: ("#4a3aa7", "D")}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def main():
    wear, end = outcomes.wear(), outcomes.endpoints(110.0)
    has_force = {e["event_id"] for e in source.read_verified(*source.overlay_spec("inputs.json"))["content"]
                 if e["kind"] == "pass_end" and e["source_id"]}
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.6), sharex=True, sharey=True, facecolor="white")
    for ax, (tool, rows) in zip(axes.flat, wear.items()):
        for b, (colour, marker) in STYLE.items():
            sel = [r for r in rows if source.parse_pass(r["event_id"])[2] == b]
            x, y = [r["tau_s"] / 1000 for r in sel], [r["wear_um"] for r in sel]
            ax.plot(x, y, color=colour, lw=1.6, zorder=2)
            for filled in (True, False):
                k = [i for i, r in enumerate(sel) if (r["event_id"] in has_force) == filled]
                ax.scatter([x[i] for i in k], [y[i] for i in k], s=24, marker=marker, zorder=3, linewidths=1.2,
                           edgecolors=colour, facecolors=colour if filled else "white")
        ax.axhline(110, color=MUTED, lw=1, zorder=1)
        ax.axvline(end[tool] / 1000, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_title(tool, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    axes[0, 0].text(0.05, 116, "110 µm limit", fontsize=8.5, color=MUTED)
    fig.supxlabel("Cutting time (thousand seconds)", fontsize=10, color=MUTED)
    fig.supylabel("Flank wear reading (µm)", fontsize=10, color=MUTED)
    keys = [Line2D([], [], color=c, marker=m, ms=6, lw=1.6, label=f"B{b}") for b, (c, m) in STYLE.items()]
    keys += [Line2D([], [], color=MUTED, marker="o", ms=6, lw=0, mfc="white", label="No usable force file"),
             Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="Registered endpoint")]
    fig.legend(handles=keys, loc="upper right", ncol=6, frameon=False, fontsize=9.5, labelcolor=INK,
               bbox_to_anchor=(0.995, 0.955))
    fig.suptitle("Wear rises steadily at each B, but the four B's of a tool sit at different levels", x=0.008,
                 y=0.985, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, metadata={"Software": None})


if __name__ == "__main__":
    main()
