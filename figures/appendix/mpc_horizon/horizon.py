"""Appendix figure: precision and corner tracking of the MPC against its horizon.

    python -m figures.appendix.mpc_horizon.horizon
"""
import json
import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures.appendix.mpc_horizon import corner_sweep
from figures.appendix.mpc_horizon.precision_sweep import JSON_PATH
from figures.style import OUT_DIR

LENGTHS = {2.0: "#9ec5ea", 4.0: "#56b4e9", 10.0: "#0072b2"}   # the corner panel's blues


def main() -> None:
    from figures.style import COLUMN_W, GRID
    with open(JSON_PATH) as f:
        prec = json.load(f)
    fig, (a, b) = plt.subplots(2, 1, figsize=(COLUMN_W, 4.6), layout="constrained")
    for length, color in LENGTHS.items():
        pts = sorted((p["step_s"], p["max_lateral_cm"]) for p in prec if p["horizon_s"] == length)
        a.plot(*zip(*pts), color=color, marker="o", markersize=2.5,
               linewidth=1.6 if length == 10.0 else 1.0, label=f"{length:g} s look-ahead")
    chosen = next(p for p in prec if p["step_s"] == 0.2 and p["horizon_s"] == 10.0)
    a.plot(0.2, chosen["max_lateral_cm"], "o", markersize=7, markerfacecolor="none",
           markeredgecolor="#e0282e", markeredgewidth=1.2, label="chosen: 50 steps of 0.2 s")
    a.set_yscale("log")
    a.set_yticks([0.5, 1, 2, 4])
    a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("step size of the horizon (s)")
    a.set_ylabel("largest distance off\nthe path (cm)")
    a.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.6)
    corner_sweep.plot(b)
    for ax, letter in ((a, "(a)"), (b, "(b)")):
        ax.grid(color=GRID, linewidth=0.5, which="major")
        ax.tick_params(which="both", top=False, right=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(-0.16, 1.0, letter, transform=ax.transAxes, fontweight="bold", va="top")
    fig.align_ylabels((a, b))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"mpc_horizon.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
