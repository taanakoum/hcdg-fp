"""Collect the release package of section 22 in docs/hcdg/release, from stored results only.

    .venv/Scripts/python.exe -B -m scripts.build_release

Writes hashes.json, per_tool.csv, excluded_queries.csv, corruption.json, convergence.csv and three figures.
"""

import csv
import json
import subprocess

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.predict_outer import CONFIG, OUT  # noqa: E402
from scripts.run_heads import RESULTS  # noqa: E402
from scripts.run_outages import PHOTO_VIEWS, VIEWS, lost, photo_view  # noqa: E402
from scripts.run_robustness import CORRUPT_FROM, STORE  # noqa: E402
from wp10_hcdg import eval as ev  # noqa: E402
from wp10_hcdg import train  # noqa: E402
from wp10_hcdg.adapters import outcomes, source  # noqa: E402

RELEASE = source.ROOT / "docs/hcdg/release"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
COLOURS = {"final": "#257de0", "A1rwWF": "#f47230", "elapsed life": "#00b894", "exposure-only": "#f47230"}
NAMES = {"final": "HCDG-FP", "A1rwWF": "A1rwWF (WP09)", "elapsed life": "Elapsed life", "exposure-only": "Exposure only"}


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def table(name, rows):
    with open(RELEASE / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def short(tool):
    return tool.split("/")[1]


def axes(width=7.0, height=4.2):
    fig, ax = plt.subplots(figsize=(width, height), dpi=160)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RELEASE / name, facecolor="white")
    plt.close(fig)


def errors_by_tool(r):
    fig, ax = axes(height=4.6)
    tools = sorted(r["models"]["final"]["per_tool"], key=lambda t: r["models"]["final"]["per_tool"][t]["mae"], reverse=True)
    ax.grid(axis="x", color=GRID, lw=0.8)
    for i, t in enumerate(tools):
        values = [r["models"][n]["per_tool"][t]["mae"] for n in ("final", "A1rwWF", "elapsed life")]
        ax.plot([min(values), max(values)], [i, i], color=GRID, lw=2, zorder=1)
    for n, marker, up in (("elapsed life", "D", -0.13), ("A1rwWF", "s", 0.13), ("final", "o", 0)):  # apart where values meet
        ax.scatter([r["models"][n]["per_tool"][t]["mae"] for t in tools], np.arange(len(tools)) + up, s=64, marker=marker, color=COLOURS[n],
                   edgecolor="white", lw=1.5, label=NAMES[n], zorder=3)
    ax.set_yticks(range(len(tools)), [short(t) for t in tools])
    ax.set_xlim(left=0)
    ax.set_xlabel("Mean absolute error of remaining life (s)", color=MUTED)
    ax.set_title("Outer tests: error for each tool, trained on the other nine", loc="left", color=INK, fontsize=11, pad=28)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, labelcolor=MUTED, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3)
    save(fig, "errors_by_tool.png")


def reliability(r):
    fig, ax = axes(4.8, 4.6)
    ax.grid(color=GRID, lw=0.8)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)))
    for n in ("exposure-only", "final"):
        d = r["reliability"][n]
        ax.plot(d["levels"], d["observed"], color=COLOURS[n], lw=2, marker="o", ms=5, markeredgecolor="white", label=NAMES[n])
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.set_xlabel("Forecast probability that failure comes by a given time", color=MUTED)
    ax.set_ylabel("How often it had come by then (tools weighted equally)", color=MUTED)
    ax.set_title("Calibration on the outer tests\n(dashed line: perfect)", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, labelcolor=MUTED, loc="upper left")
    save(fig, "calibration.png")


def outages(r):
    line = r["models"]["elapsed life"]["mae"]
    names = sorted(r["views"], key=lambda v: r["views"][v]["mae"], reverse=True)
    fig, ax = axes(8.4, 8.4)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.barh(range(len(names)), [r["views"][v]["mae"] for v in names], height=0.62, color=COLOURS["final"])
    for i, v in enumerate(names):
        m = r["views"][v]
        ax.text(m["mae"] - 8, i, f"{m['mae']:.0f}", va="center", ha="right", color="white", fontsize=8)
        ax.text(line + 60, i, f"{100 * m['coverage90']:.0f}%", va="center", ha="center", color=INK, fontsize=8)
    ax.plot([line, line], [-0.6, len(names) - 0.4], color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.text(line - 8, len(names) - 0.3, f"elapsed life {line:.0f}", color=MUTED, fontsize=8, ha="right", va="bottom")
    ax.text(line + 60, len(names) - 0.3, "90% interval\ncovers", color=MUTED, fontsize=8, ha="center", va="bottom")
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlim(0, line + 110)
    ax.set_ylim(-0.8, len(names) + 0.9)
    ax.set_xlabel("Mean absolute error of remaining life (s)", color=MUTED)
    ax.set_title("Outer tests with lost, late or corrupted data", loc="left", color=INK, fontsize=11, pad=18)
    save(fig, "outages.png")


def main():
    RELEASE.mkdir(exist_ok=True)
    r, y = load("step-10-outer"), ev.truth()

    def git(*a, at=source.ROOT):
        return subprocess.run(["git", *a], cwd=at, capture_output=True, text=True, check=True).stdout.strip()
    watched = ["manifest.json", "requirements.lock", "data/folds.json", "data/events/events.parquet", "data/events/parents.parquet",
               *(f"data/outcomes/{n}.parquet" for n in ("wear", "targets", "endpoints", "queries")),
               *(p.relative_to(source.ROOT).as_posix() for d in ("data/features", "data/corrupted") for p in sorted((source.ROOT / d).glob("*.npz"))),
               CONFIG.relative_to(source.ROOT).as_posix(), "data/predictions/SEAL.json",
               *(p.relative_to(source.ROOT).as_posix() for p in sorted(RESULTS.glob("*.json")))]
    seal = json.loads((OUT / "SEAL.json").read_text(encoding="utf-8"))
    (RELEASE / "hashes.json").write_text(json.dumps(dict(
        forecasts_made_at_commit=seal["commit"], wp09_commit=git("rev-parse", "HEAD", at=source.HMM),
        sha256={n: ev.digest(source.ROOT / n) for n in watched}, predictions=seal["files"]), indent=1) + "\n", encoding="utf-8", newline="\n")
    table("per_tool.csv", [dict(model=n, tool=short(t), **{k: "" if v.get(k) is None else round(v[k], 4) for k in (
        "n", "mae", "mae_median", "bias", "near_end_mae", "coverage90", "width", "interval_score", "log_score")})
        for n, m in r["models"].items() for t, v in sorted(m["per_tool"].items(), key=lambda q: int(short(q[0])[1:]))])
    ends = {q["tool_id"]: q["endpoint_s"] for q in outcomes.read_store("endpoints") if q["registered"]}
    rows = [dict(event=q["event_id"], tool=short(q["tool_id"]), exposure_s=round(q["exposure_s"], 3), reason="at or after the 110 um endpoint")
            for q in outcomes.read_store("targets") if q["event_id"] not in y[q["tool_id"]]]
    if any(q["exposure_s"] < ends[f"nonastreda/{q['tool']}"] - 1e-3 for q in rows) or len(rows) + sum(map(len, y.values())) != 512:
        raise ValueError("a query is missing for another reason")
    table("excluded_queries.csv", rows)
    passes = {t: len(train.pass_ends(t)[0]) for t in y}
    drawn = {v: {short(t): sorted(int(k) for k in lost(t, v, n)) for t, n in passes.items()} for v in {w for q in VIEWS.values() for w in q}
             if v.endswith("% never recorded") or v.startswith("10 passes")}
    late = {short(t): sorted(photo_view(t, "1-5 passes late")[1].items()) for t in passes if "1-5 passes late" in PHOTO_VIEWS}
    (RELEASE / "corruption.json").write_text(json.dumps(dict(
        seeds="zlib.crc32(f'{tool}/{view}') for lost and late passes; row number in data/features/force.npz for force noise",
        photos=f"60% brightness and Gaussian blur of 1% of the width from pass {CORRUPT_FROM + 1} on",
        force=f"gain 0.7 and white noise of 0.3 standard deviations from pass {CORRUPT_FROM + 1} on", features=STORE.relative_to(source.ROOT).as_posix(),
        lost_pass_indices=dict(sorted(drawn.items())), late_by_passes=late), indent=1) + "\n", encoding="utf-8", newline="\n")
    table("convergence.csv", load("step-05-convergence"))
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9})
    errors_by_tool(r)
    reliability(r)
    outages(r)
    print("written", sorted(p.name for p in RELEASE.iterdir()), "| largest calibration gap",
          round(float(np.max(np.abs(np.array(r["reliability"]["final"]["observed"]) - r["reliability"]["final"]["levels"]))), 3))


if __name__ == "__main__":
    main()
