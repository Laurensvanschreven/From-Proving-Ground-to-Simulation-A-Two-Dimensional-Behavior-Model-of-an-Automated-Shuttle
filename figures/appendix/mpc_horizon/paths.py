"""Appendix figure: the synthetic paths of the horizon study.

    python -m figures.appendix.mpc_horizon.paths
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.style import OUT_DIR
from shuttle_sim.planning.path.synthetic import s_curve, straight, turn_90
from figures.appendix.mpc_horizon.study import TRANSITION_M, corner_run, min_turning_radius_m
from shuttle_sim.config import SimConfig

RADII_M = (2.0, 3.0, 4.0, 5.0, 6.0)
DRIVEN_RADIUS_M = 3.0


def main() -> None:
    from figures.style import COLUMN_W, GRID, INK, PLOT_DASH
    fig = plt.figure(figsize=(COLUMN_W, 4.1), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[0.62, 1.5])
    tops = top.subplots(1, 3, sharey=True)
    b = bottom.subplots()
    # (a) the three normal paths, one small panel each, the same scale
    for ax, (name, make) in zip(tops, (("straight", straight), ("90° turn", turn_90),
                                       ("S-curve", s_curve))):
        p = make()
        ax.plot(p.x, p.y, color=INK, linewidth=1.2)
        ax.plot(p.x[0], p.y[0], "o", color=INK, markersize=2.5)
        ax.set_title(name, fontsize=7, pad=2)
    a = tops[0]
    # (b) the tight corners, aligned at the start of the curve
    cmap = plt.get_cmap("Blues")
    for k, r in enumerate(RADII_M):
        p = turn_90(r, TRANSITION_M)
        x, y = np.asarray(p.x) - 20.0, np.asarray(p.y)
        keep = x > -5.0
        b.plot(x[keep], y[keep], color=cmap(0.35 + 0.6 * k / (len(RADII_M) - 1)), linewidth=1.0,
               label=f"R {r:g} m")
    r_min = min_turning_radius_m()
    p = turn_90(r_min, TRANSITION_M)
    x = np.asarray(p.x) - 20.0
    keep = x > -5.0
    b.plot(x[keep], np.asarray(p.y)[keep], color=INK, linewidth=0.9, linestyle=PLOT_DASH,
           label=f"smallest turning radius, {r_min:.2f} m")
    run = corner_run(DRIVEN_RADIUS_M, slow=True, cfg=SimConfig())
    xy = np.array([(s.x, s.y) for s in run.states])
    b.plot(xy[:, 0] - 20.0, xy[:, 1], color="#e0282e", linewidth=1.3,
           label=f"driven, R {DRIVEN_RADIUS_M:g} m (chosen horizon)")
    for ax in (*tops, b):
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.grid(color=GRID, linewidth=0.5)
        ax.tick_params(which="both", top=False, right=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in tops:
        ax.set_xlim(-5, 72)
        ax.set_ylim(-5, 42)
        ax.set_xticks([0, 30, 60])
    tops[0].set_ylabel("y (m)")
    b.set_ylabel("y (m)")
    b.set_xlim(-6, 9)
    b.set_ylim(-1, 10)
    b.legend(loc="upper left", frameon=False, fontsize=6, handlelength=1.6, borderaxespad=0.1)
    top.text(0.0, 1.0, "(a)", fontweight="bold", va="top")
    bottom.text(0.0, 1.0, "(b)", fontweight="bold", va="top")
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"mpc_paths.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
