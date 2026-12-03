"""Draw the report figures from the saved results.

    uv run python -m swingseq.figures      # writes figures/*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import EVENT_NAMES

RESULTS, OUT = Path("results"), Path("figures")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9a9a9a"

# name -> (label, colour); colour stays with the model across figures
RUNS = {
    "baseline": ("Baseline", GREY),
    "augment": ("Augmentation", YELLOW),
    "motion-only": ("Motion", AQUA),
    "motion": ("Motion + augmentation", BLUE),
    "soft-labels": ("Motion + aug. + soft labels", MAGENTA),
}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 200,
    "legend.frameon": False,
})


def history(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def errors(name: str, key: str = "chunked_argmax") -> tuple[np.ndarray, np.ndarray]:
    """Per-clip absolute frame error for the 8 events, and each clip's tolerance."""
    rows = json.loads((RESULTS / f"{name}-errors.json").read_text())
    err = np.array([np.abs(np.array(r[key]) - np.array(r["truth"])) for r in rows])
    return err, np.array([r["tol"] for r in rows])[:, None]


def pct(ax, axis="y"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def fig_models():
    """All five models, as trained and with the inference-only improvements."""
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    names = list(RUNS)
    trained = [history(n)["eval"][-1]["pce"] for n in names]
    best = []
    for n in names:
        rows = json.loads((RESULTS / f"{n}-errors.json").read_text())
        best.append(np.mean([np.abs(np.array(r["full_ordered"]) - np.array(r["truth"])) <= r["tol"] for r in rows]))
    y = np.arange(len(names))[::-1]
    ax.barh(y + 0.19, trained, 0.36, color=BLUE, label="As trained")
    ax.barh(y - 0.19, best, 0.36, color="#9dc8f7", label="+ whole-clip context and ordered decoding")
    for yi, a, b in zip(y, trained, best):
        ax.text(a + 0.004, yi + 0.19, f"{a:.1%}", va="center", fontsize=8)
        ax.text(b + 0.004, yi - 0.19, f"{b:.1%}", va="center", fontsize=8, color=MUTED)
    ax.axvline(0.761, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.text(0.761, len(names) - 0.42, " GolfDB paper, 76.1%", fontsize=7.5, color=MUTED, va="bottom")
    ax.set_yticks(y, [RUNS[n][0] for n in names])
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.set_xlim(0.6, 0.86)
    ax.set_ylim(-0.6, len(names) - 0.1)
    pct(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Events within tolerance (PCE), split 1, 350 clips")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=2, fontsize=7.5)
    ax.set_title("Motion input gives the largest gain; soft labels hurt")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_models.png")


def fig_per_event():
    """Per-event accuracy, baseline against the best model."""
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    x = np.arange(len(EVENT_NAMES))
    for off, name in ((-0.2, "baseline"), (0.2, "motion")):
        vals = [history(name)["eval"][-1]["per_event"][e] for e in EVENT_NAMES]
        ax.bar(x + off, vals, 0.36, color=RUNS[name][1], label=RUNS[name][0])
        for xi, v in zip(x, vals):
            ax.text(xi + off, v + 0.015, f"{v:.0%}", ha="center", fontsize=7.5, color=INK if name == "motion" else MUTED)
    ax.set_xticks(x, [e.replace("-", "-\n", 1) if len(e) > 9 else e for e in EVENT_NAMES], fontsize=8)
    ax.tick_params(axis="x", colors=INK, length=0)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    pct(ax)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Within tolerance")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8, borderaxespad=0.2)
    ax.set_title("The errors, and the gains, are at the still ends of the swing", pad=22)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_per_event.png")


def fig_tolerance():
    """Accuracy as the tolerance is widened: misses on Address and Finish are near-misses."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    mult = np.arange(1, 11)
    groups = [("Address", [0], ORANGE), ("Finish", [7], AQUA), ("Other six events", list(range(1, 7)), BLUE)]
    for ax, name in zip(axes, ("baseline", "motion")):
        err, tol = errors(name)
        for label, cols, colour in groups:
            curve = [(err[:, cols] <= m * tol).mean() for m in mult]
            ax.plot(mult, curve, color=colour, lw=2, marker="o", ms=3.5, label=label)
        ax.set_title(RUNS[name][0], fontweight="normal")
        ax.set_xticks([1, 2, 3, 5, 10], ["1x", "2x", "3x", "5x", "10x"])
        ax.set_xlim(0.6, 10.4)
        ax.set_ylim(0, 1.04)
        ax.set_xlabel("Tolerance, as a multiple of the standard one")
        pct(ax)
    axes[0].set_ylabel("Within tolerance")
    fig.suptitle("Most misses on Address and Finish are a few frames off", x=0.01, ha="left", fontweight="bold", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig3_tolerance.png")


def fig_training():
    """Validation accuracy at the four checkpoints of each run."""
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ends = []
    for name, (label, colour) in RUNS.items():
        ev = history(name)["eval"]
        xs, ys = [e["iteration"] for e in ev], [e["pce"] for e in ev]
        ax.plot(xs, ys, color=colour, lw=2, marker="o", ms=4)
        ends.append([ys[-1], label, colour])
    # direct labels at the line ends, nudged apart so they do not collide
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.011)
    for y, label, colour in ends:
        ax.plot([11150, 11350], [y, y], color=colour, lw=2, clip_on=False)
        ax.text(11450, y, label, va="center", fontsize=8, color=INK, clip_on=False)
    ax.set_xticks([2750, 5500, 8250, 11000], ["2,750", "5,500", "8,250", "11,000"])
    ax.set_xlim(2400, 11100)
    ax.set_ylim(0.64, 0.82)
    ax.set_yticks([0.65, 0.70, 0.75, 0.80])
    pct(ax)
    ax.set_xlabel("Training iteration (batch size 4)")
    ax.set_ylabel("Events within tolerance (PCE)")
    ax.set_title("Validation accuracy during training")
    fig.tight_layout()
    fig.subplots_adjust(right=0.70)
    fig.savefig(OUT / "fig4_training.png")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for f in (fig_models, fig_per_event, fig_tolerance, fig_training):
        f()
        plt.close("all")
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
