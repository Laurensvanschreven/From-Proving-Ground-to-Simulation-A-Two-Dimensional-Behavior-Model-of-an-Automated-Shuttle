"""Appendix figure: braking levels. Recorded braking pieces of the calibration runs, grouped by
a Gaussian mixture on their log deceleration (fitting/outer_area/levels.py).

    python -m figures.appendix.braking_levels
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.style import OUT_DIR
from fitting.outer_area.levels import K_MAX, groups, pieces
from fitting.replay import calibration_runs

GROUP_COLORS = ("#0072b2", "#56b4e9", "#009e73", "#ff9500", "#e0282e")   # by increasing mean


def main() -> None:
    from figures.style import COLUMN_W, GRID, INK
    ps = pieces(calibration_runs(with_others=False))
    rates = np.array([p["rate"] for p in ps])
    best, bic, group = groups(rates)
    order = np.argsort(best.means_.ravel())
    k = best.n_components
    print(f"{len(rates)} pieces; BIC per K: " + ", ".join(f"{i + 1}: {b:.0f}" for i, b in enumerate(bic)))
    for g, i in enumerate(order):
        print(f"  group {g + 1}: mean {np.exp(best.means_[i, 0]):.2f} m/s², "
              f"{(group == g).sum()} pieces")

    fig = plt.figure(figsize=(COLUMN_W, 5.6), layout="constrained")
    grid_ = fig.add_gridspec(3, 1, height_ratios=(2.1, 1, 0.9))
    ax, hx, bx = (fig.add_subplot(grid_[i]) for i in range(3))
    # top: every piece from its own start, colored by its group
    for g in range(k):
        mine = [p for p, gg in zip(ps, group) if gg == g]
        for p in mine:                       # every piece light
            ax.plot(p["t"], p["lost"], color=GROUP_COLORS[g], linewidth=0.6, alpha=0.4)
        # the group's median: the median slope as a line, over the whole span of its pieces
        slope = float(np.median([p["rate"] for p in mine]))
        length = float(np.max([p["t"][-1] for p in mine]))   # as long as the group's pieces reach
        line = np.linspace(0, length, 20)
        ax.plot(line, slope * line, color=GROUP_COLORS[g], linewidth=0.9, zorder=10,
                linestyle=(0, (4, 2)),
                label=f"{slope:.2f} m/s² ({len(mine)})")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 6.2)
    ax.set_xlabel("time since start of piece (s)")
    ax.set_ylabel("speed lost (m/s)")
    ax.legend(loc="upper right", frameon=False, ncol=2, columnspacing=1.0, title="group median (pieces)", title_fontsize=7)
    # bottom: counts per log-spaced bin, the components scaled to counts in the same bins
    bins = np.logspace(np.log10(0.1), np.log10(6.0), 45)
    width = np.log(bins[1]) - np.log(bins[0])                # bin width in log units
    hx.hist(rates, bins, color="#d6d5cf")
    grid = np.logspace(np.log10(0.1), np.log10(6.0), 800)
    lg = np.log(grid)
    for g, i in enumerate(order):
        m, s, w = best.means_[i, 0], np.sqrt(best.covariances_.ravel()[i]), best.weights_[i]
        dens = w * np.exp(-0.5 * ((lg - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))   # per log unit
        hx.plot(grid, dens * width * len(rates), color=GROUP_COLORS[g], linewidth=1.1)
    hx.set_xscale("log")
    hx.set_xlabel("deceleration of the piece (m/s²)")
    hx.set_ylabel("pieces per bin")
    # (c) BIC against the number of groups, the chosen one marked
    bx.plot(range(1, K_MAX + 1), bic, "o-", color=INK, markersize=3, linewidth=0.9)
    bx.plot(k, bic[k - 1], "o", color="#e0282e", markersize=6, zorder=5)
    bx.set_xlabel("number of groups")
    bx.set_ylabel("BIC")
    bx.set_xticks(range(1, K_MAX + 1))
    lo, hi = bic.min(), bic.max()
    bx.set_ylim(lo - 0.08 * (hi - lo), hi + 0.3 * (hi - lo))   # headroom for the panel letter
    for letter, a_ in zip("abc", (ax, hx, bx)):     # inside each panel, top left
        a_.text(0.02, 0.97, f"({letter})", transform=a_.transAxes, ha="left", va="top",
                fontsize=8, fontweight="bold", zorder=20,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))
    fig.align_ylabels((ax, hx, bx))                  # the y titles in one line
    for a in (ax, hx, bx):
        a.grid(color=GRID, linewidth=0.5)
        a.set_axisbelow(True)
        a.tick_params(which="both", top=False, right=False)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"braking_levels.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
