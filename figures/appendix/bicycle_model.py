"""Appendix figure: the kinematic bicycle model about the point without side slip."""
import math

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

from figures.draw.vehicle_outline import draw_outline
from figures.paper.four_wheel_steering import LW, angle_mark, dimension, unit, wheel
from common.params import load_params

R = 5.5                        # drawn turning radius of I_m: a clear steering angle
MODEL = "black"                # the model; set a color here to set it apart from the shuttle


def draw(ax, fit_color: str | None = None) -> float:
    """The schematic on `ax`; with `fit_color`, the fitted point without side slip I and its
    distance e behind G drawn in that color."""
    fit = fit_color or MODEL
    v = load_params("vehicle")
    length, width, wheelbase = v["length_m"], v["width_m"], v["wheelbase_m"]
    e = v["no_slip_behind_gps_m"] - v["gps_ahead_of_center_m"]
    up = math.pi / 2
    Im = np.zeros(2)                                  # the model's reference point
    F = np.array([0.0, wheelbase])                    # virtual front wheel
    G = np.array([0.0, e])                            # body center, GPS point
    I = np.array([-R, 0.0])
    delta = math.atan(wheelbase / R)

    ax.set_aspect("equal")
    ax.axis("off")

    # shuttle outline, under the model lines
    draw_outline(ax, (0.0, e), length, width, heading="up", lw=LW * 0.8, zorder=-1)

    ax.plot([0, 0], [e - length / 2 - 0.3, wheelbase + 0.75], color="black", lw=LW * 0.7,
            linestyle=(0, (8, 2, 1, 2)), zorder=1)

    # the four wheels, each perpendicular to its line to I
    track = 1.55
    for along in (e + wheelbase / 2, e - wheelbase / 2):
        for side in (-track / 2, track / 2):
            p_wheel = np.array([side, along])
            angle = up + math.atan2(along, R + side)
            wl, ww = 0.62, 0.24
            corners = [(-wl / 2, -ww / 2), (wl / 2, -ww / 2), (wl / 2, ww / 2),
                       (-wl / 2, ww / 2)]
            ax.add_patch(Polygon([p_wheel + x * unit(angle) + y * unit(angle + up)
                                  for x, y in corners], closed=True, facecolor="0.72",
                                 edgecolor="0.35", lw=LW * 0.7, zorder=0))

    # the bicycle: rear wheel at I_m (unsteered), front wheel L ahead, steered by delta
    ax.plot(*np.column_stack([Im, F]), color=MODEL, lw=LW, zorder=3)
    # model wheels, white, over the outline
    wheel(ax, Im, up, MODEL, fill="white", zorder=-0.5)
    wheel(ax, F, up + delta, MODEL, fill="white", zorder=-0.5)
    for sign in (1, -1):
        ax.plot(*np.column_stack([F, F + sign * 0.6 * unit(up + delta)]), color=MODEL,
                lw=LW * 0.5, zorder=3)
    # turning center: on the perpendicular through I_m, and on the front wheel's normal
    ax.plot(*np.column_stack([I, Im]), color=MODEL, lw=LW, zorder=1)
    ax.plot(*np.column_stack([I, F]), color=MODEL, lw=LW * 0.7, zorder=1)
    s = 0.22
    ax.plot([-s, -s, 0], [0, s, s], color=MODEL, lw=LW * 0.7)

    # points and labels
    ax.plot(*I, "o", markersize=2.5, color="black", zorder=6)
    ax.plot(*Im, "o", markersize=3.2 if fit_color else 2.5,
            markerfacecolor=fit_color or "white", markeredgecolor=fit, markeredgewidth=LW,
            zorder=6)
    ax.plot(*G, "o", markersize=2.5, color="black", zorder=6)
    ax.text(I[0] + 0.05, I[1] - 0.14, r"$\mathrm{ICR}$", ha="left", va="top")
    # the state's point, pointed at from outside the body
    ax.annotate(r"$I\,(x, y)$", xy=Im + [-0.05, -0.05], xytext=Im + [-2.3, -1.25], color=fit,
                ha="center", va="center", zorder=7,
                arrowprops=dict(arrowstyle="-|>", color=fit, lw=LW, mutation_scale=5,
                                shrinkA=0, shrinkB=1, relpos=(0.85, 1.0)))
    # the map's axes, bottom left
    O = np.array([I[0] + 0.1, e - length / 2 - 0.35])
    for tip, label, at in ((O + [0.65, 0.0], r"$x$", O + [0.75, 0.0]),
                           (O + [0.0, 0.65], r"$y$", O + [0.12, 0.6])):
        ax.add_patch(FancyArrowPatch(O, tip, arrowstyle="-|>", mutation_scale=6, lw=LW,
                                     color="black", zorder=5, shrinkA=0, shrinkB=0))
        ax.text(*at, label, ha="left", va="center")
    ax.text(G[0] - 0.13, G[1] - 0.01, r"$G$", ha="right", va="center")
    ax.text(-R / 2, 0.08, r"$R = 1/\kappa$", ha="center", va="bottom", color=MODEL)

    # velocity of I_m (along the heading psi: no side slip) and the yaw rate
    ax.add_patch(FancyArrowPatch(Im + [0.0, 0.07], Im + [0.0, 0.66], arrowstyle="-|>",
                                 mutation_scale=6, lw=1.4, color=MODEL, zorder=5, shrinkA=0,
                                 shrinkB=0))
    ax.text(-0.14, 0.52, r"$v$", ha="right", va="center", color=MODEL)
    # yaw rate around G
    Y = np.array([0.0, e])
    radius, start, end = 0.36, math.radians(-60), math.radians(140)
    arc = Y + radius * np.column_stack([np.cos(np.linspace(start, end, 60)),
                                        np.sin(np.linspace(start, end, 60))])
    ax.plot(*arc[:-3].T, color="black", lw=LW, zorder=5)
    ax.add_patch(FancyArrowPatch(arc[-4], arc[-1], arrowstyle="-|>", mutation_scale=5, lw=LW,
                                 color="black", zorder=5, shrinkA=0, shrinkB=0))
    ax.text(Y[0] + 0.3, Y[1] + radius + 0.17, r"$\dot\psi$", ha="center", va="center", zorder=6)
    angle_mark(ax, F, 0.6, up, up + delta, r"$\delta$", 0.85, MODEL)

    # dimensions: L and e right of the axis, the body length l and width w
    x0 = width / 2
    dimension(ax, (0.0, 0.0), (0.0, wheelbase), -(x0 + 0.75), r"$L$", 0.25, MODEL)
    dimension(ax, (0.0, 0.0), (0.0, e), -(x0 + 0.35), r"$e$", 0.22,
              *([fit_color] if fit_color else []))
    dimension(ax, (0.0, e - length / 2), (0.0, e + length / 2), -(x0 + 1.4), r"$l$", 0.25)
    side = e - length / 2 + 0.6                # where the sides are still straight
    dimension(ax, (-x0, side), (x0, side), -0.9, r"$w$", 0.22)

    ax.set_xlim(I[0] - 0.4, width / 2 + 1.9)
    ax.set_ylim(e - length / 2 - 0.75, wheelbase + 0.95)
    return delta
