"""Paper figure: the model architecture.

    python -m figures.paper.architecture
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from shuttle_sim.config import RatesConfig
from figures.style import OUT_DIR

COLUMN_IN = 3.45               # one column of a two-column paper
INK, LIGHT = "#0b0b0b", "#ededed"
LW = 0.8
SMALL = 7
plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "mathtext.fontset": "cm"})


def box(ax, x, y, w, h, text="", fill="white", z=2):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=INK, lw=LW, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=SMALL,
                zorder=z + 1, linespacing=1.15)


def arrow(ax, points, text="", at=None, ha="left"):
    """A polyline from points[0] to points[-1] with the head at the end."""
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=LW, zorder=1.5,
                solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=6,
                                 color=INK, lw=LW, zorder=1.5, shrinkA=0, shrinkB=0))
    if text:
        ax.text(*at, text, ha=ha, va="center", fontsize=SMALL, zorder=5)


def main() -> None:
    rates = RatesConfig()
    width_u, height_in = 100, 3.6           # the axes in units of equal length in x and y
    fig, ax = plt.subplots(figsize=(COLUMN_IN, height_in))
    ax.set_xlim(0, width_u)
    ax.set_ylim(0, width_u * height_in / COLUMN_IN)
    ax.axis("off")
    x0, x1 = 18, 99.5                       # the blocks
    blocks = [("Global planner", "once per run", 84, 100),
              ("Motion controller", f"every {1 / rates.control_hz:g} s", 29, 78),
              ("Vehicle", f"every {1 / rates.physics_hz:g} s", 3, 23)]
    for name, scale, lo, hi in blocks:
        box(ax, x0, lo, x1 - x0, hi - lo, fill=LIGHT, z=0)
        ax.text(x0 + 1, hi - 1, name, fontsize=SMALL, weight="bold", va="top")
        ax.text(x1 - 1, hi - 1, scale, fontsize=SMALL, style="italic", va="top", ha="right")

    # global planner
    box(ax, 20, 85.5, 19, 9.5, "route on\nlane graph")
    box(ax, 43, 85.5, 13, 9.5, "path")
    box(ax, 60, 85.5, 22, 9.5, "speed profile\n$v^{\\mathrm{free}}(s)$")
    arrow(ax, [(39, 90.25), (43, 90.25)])
    arrow(ax, [(56, 90.25), (60, 90.25)])

    # motion controller: the interaction modules, grouped, then the MPC
    ax.add_patch(Rectangle((19.5, 57), x1 - 1.5 - 19.5, 16.5, facecolor="none", edgecolor=INK,
                           lw=0.6, ls=(0, (3, 2)), zorder=0.5))
    ax.text(20.5, 72.8, "interaction modules", fontsize=SMALL, style="italic", va="top")
    top, h = 58, 9.5
    modules = [(21, 15.5, "car\nfollowing", "$v^{\\mathrm{fol}}$"),
               (38.5, 12, "outer\narea", "$v^{\\mathrm{out}}$"),
               (52.5, 14, "junction\ncheck", "$v^{\\mathrm{jun}}$")]
    mx, my, r = 44, 47, 3.6                 # the minimum of the profile and the caps
    for x, w, name, sym in modules:
        box(ax, x, top, w, h, name)
        c = x + w / 2
        bend = (c, 52.8)
        d = math.hypot(bend[0] - mx, bend[1] - my)
        arrow(ax, [(c, top), bend, (mx + (bend[0] - mx) * r / d, my + (bend[1] - my) * r / d)])
        ax.text(c + 0.8, 54.6, sym, ha="left", va="center", fontsize=SMALL)
    ex0, ex1 = 76, 92
    box(ax, ex0, top, ex1 - ex0, h, "safety\ncorridor")
    ax.add_patch(plt.Circle((mx, my), r, facecolor="white", edgecolor=INK, lw=LW, zorder=2))
    ax.text(mx, my, "min", ha="center", va="center", fontsize=SMALL, zorder=3)
    box(ax, 31, 31.5, 26, 8.5, "controller (MPC)")
    arrow(ax, [(mx, my - r), (mx, 40)], "$v^{\\mathrm{ref}}(s)$", at=(mx + 0.8, 41.8))
    # planner path to the modules and the MPC
    vx, px, hop = 74, 70.5, 1.6
    arrow(ax, [(49.5, 85.5), (49.5, 78)])
    ax.text(48.7, 81, "path", fontsize=SMALL, va="center", ha="right")
    ax.plot([49.5, px, px], [81, 81, my + hop], color=INK, lw=LW, zorder=1.5)
    arrow(ax, [(px, my - hop), (px, 35.75), (57, 35.75)])
    arrow(ax, [(vx, 85.5), (vx, my), (mx + r, my)])
    ax.text(vx + 0.8, 81, "$v^{\\mathrm{free}}(s)$", fontsize=SMALL, va="center", ha="left")

    # vehicle
    box(ax, 20, 5, x1 - 2 - 20, 12, "vehicle model (kinematic bicycle, 4WS)")
    arrow(ax, [(mx, 31.5), (mx, 17)], "$a,\\ \\delta$", at=(mx - 1, 26), ha="right")
    ec = ex0 + 3.5                          # the emergency brake replaces the MPC's acceleration
                                            # (left of the vehicle's rate label)
    arrow(ax, [(ec, top), (ec, 17)], "emergency brake: $a$", at=(ec - 1, 26), ha="right")

    # the vehicle's state back up (left)
    sx = 15
    ax.plot([20, sx, sx], [11, 11, 62.75], color=INK, lw=LW, zorder=1.5)
    arrow(ax, [(sx, 62.75), (21, 62.75)])
    arrow(ax, [(sx, 35.75), (31, 35.75)])
    ax.text(sx - 1, 37, "vehicle state", rotation=90, ha="right", va="center", fontsize=SMALL)

    # inputs, left
    arrow(ax, [(0.5, 90.25), (20, 90.25)])
    ax.text(0.5, 91.8, "map, start,\ngoal\n$(x, y, \\psi, v)$", fontsize=SMALL, va="bottom")
    arrow(ax, [(0.5, 69), (19.5, 69)])
    ax.text(0.5, 70.5, "other road\nusers\n(delayed)", fontsize=SMALL, va="bottom")

    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"architecture.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
