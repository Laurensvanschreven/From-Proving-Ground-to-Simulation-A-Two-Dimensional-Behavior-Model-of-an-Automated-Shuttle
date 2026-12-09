"""Paper figure: the four-wheel-steered shuttle as a single-track model (Spentzas et al. 2001,
doi:10.1007/s100100100060).

    python -m figures.paper.four_wheel_steering
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

from common.params import load_params
from figures.style import OUT_DIR

R2 = 6.0                       # drawn turning radius of I_m
COLUMN_IN = 3.45               # one column of a two-column paper
WHEEL = (0.75, 0.24)
LW = 0.6
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})


def unit(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def wheel(ax, center, angle, color="black", fill=None, zorder=4):
    """A wheel outline at `center`, its rolling direction at `angle` (from the x axis)."""
    wl, ww = WHEEL
    corners = [(-wl / 2, -ww / 2), (wl / 2, -ww / 2), (wl / 2, ww / 2), (-wl / 2, ww / 2)]
    pts = [center + x * unit(angle) + y * unit(angle + math.pi / 2) for x, y in corners]
    ax.add_patch(Polygon(pts, closed=True, fill=fill is not None, facecolor=fill or "none",
                         edgecolor=color, lw=LW, zorder=zorder,
                         joinstyle="round"))


def angle_mark(ax, center, radius, start, end, label, label_radius, color="black"):
    """An angle from `start` to `end` (radians) as an arc with arrowheads at both ends."""
    a, b = center + radius * unit(start), center + radius * unit(end)
    rad = math.tan((end - start) / 4)              # quadratic Bezier on the circle
    ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="<|-|>",
                                 mutation_scale=4, lw=LW, color=color, zorder=5,
                                 shrinkA=0, shrinkB=0))
    ax.text(*(center + label_radius * unit((start + end) / 2)), label, ha="center",
            va="center", color=color)


def dimension(ax, p0, p1, offset, label, label_offset=0.28, color="black"):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]])
    a, b = p0 + offset * n, p1 + offset * n
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>", mutation_scale=4, lw=LW * 0.8,
                                 color=color, shrinkA=0, shrinkB=0))
    for p, q in ((p0, a), (p1, b)):
        ax.plot(*np.column_stack([p, q + 0.1 * np.sign(offset) * n]), color=color,
                lw=LW * 0.5)
    ax.text(*((a + b) / 2 + label_offset * np.sign(offset) * n), label, ha="center",
            va="center", color=color)


def main() -> None:
    v = load_params("vehicle")
    length, width, wheelbase = v["length_m"], v["width_m"], v["wheelbase_m"]
    e = v["no_slip_behind_gps_m"] - v["gps_ahead_of_center_m"]
    a = b = wheelbase / 2
    up = math.pi / 2                                  # heading: the vehicle drives up the page
    G, Af, Ar, Im = np.zeros(2), np.array([0.0, a]), np.array([0.0, -b]), np.array([0.0, -e])
    I = np.array([-R2, -e])                           # left turn: the turning center to the left
    R = float(np.hypot(*(G - I)))
    beta = math.asin(e / R)
    delta_f = math.atan((a + e) / R2)
    delta_r = -math.atan((b - e) / R2)

    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.35))
    ax.set_aspect("equal")
    ax.axis("off")

    # body outline and longitudinal axis
    ax.add_patch(Polygon([(-width / 2, -length / 2), (width / 2, -length / 2),
                          (width / 2, length / 2), (-width / 2, length / 2)], closed=True,
                         fill=False, edgecolor="black", lw=LW, linestyle=(0, (4, 2)), zorder=2))
    ax.plot([0, 0], [-length / 2 - 0.3, length / 2 + 0.3], color="black", lw=LW * 0.7,
            linestyle=(0, (8, 2, 1, 2)), zorder=1)

    # the single-track wheels, perpendicular to their line to I
    for p, delta in ((Af, delta_f), (Ar, delta_r)):
        wheel(ax, p, up + delta)
        ax.plot(*np.column_stack([I, p]), color="black", lw=LW * 0.7, zorder=1)
    # triangle I - I_m - G, right-angled at I_m
    ax.plot(*np.column_stack([I, Im]), color="black", lw=LW, zorder=1)
    ax.plot(*np.column_stack([I, G]), color="black", lw=LW, zorder=1)
    s = 0.22
    ax.plot([Im[0] - s, Im[0] - s, Im[0]], [Im[1], Im[1] + s, Im[1] + s], color="black",
            lw=LW * 0.7)

    # points
    for p in (G, I):
        ax.plot(*p, "o", markersize=2.5, color="black", zorder=6)
    ax.plot(*Im, "o", markersize=2.5, markerfacecolor="white", markeredgecolor="black",
            markeredgewidth=LW, zorder=6)
    ax.text(G[0] + 0.12, G[1] - 0.1, r"$G$", va="top")
    ax.text(Im[0] + 0.15, Im[1] - 0.05, r"$I_m$", va="top")
    ax.text(Af[0] + 0.3, Af[1] + 0.1, r"$A_f$")
    ax.text(Ar[0] + 0.3, Ar[1] - 0.15, r"$A_r$", va="top")
    ax.text(I[0] - 0.12, I[1] - 0.12, r"$I$", ha="right", va="top")
    ax.text(-2.2, Im[1] + 0.08, r"$R_2 = 1/\kappa$", ha="center", va="bottom")
    ax.text(*((I + G) / 2 + [-0.1, 0.22]), r"$R$", ha="center")

    # velocity of G against the heading (the body axis): the slip angle beta; the yaw rate
    arrow = 0.95                                      # ends below the front wheel
    ax.add_patch(FancyArrowPatch(G, G + arrow * unit(up + beta), arrowstyle="-|>",
                                 mutation_scale=6, lw=1.2, color="black", zorder=5,
                                 shrinkA=0, shrinkB=0))
    ax.text(*(G + arrow * unit(up + beta) + [-0.08, -0.05]), r"$v$", ha="right", va="top")
    angle_mark(ax, G, 0.75, up, up + beta, r"$\beta$", 0.6)
    ax.texts[-1].set_position(G + [0.17, 0.42])
    ax.add_patch(FancyArrowPatch(G + [0.42, -0.55], G + [0.42, 0.45],
                                 connectionstyle="arc3,rad=0.55", arrowstyle="-|>",
                                 mutation_scale=5, lw=LW, color="black", zorder=5))
    ax.text(G[0] + 0.72, G[1] + 0.05, r"$\dot\psi$", ha="left", va="center")

    # angles at I (beta) and at the wheels (delta_f, delta_r)
    to_g = math.atan2(*(G - I)[::-1])
    angle_mark(ax, I, 2.4, 0.0, to_g, r"$\beta$", 2.65)
    angle_mark(ax, Af, 0.7, up, up + delta_f, r"$\delta_f$", 0.95)
    down = -math.pi / 2                               # rear: behind the wheel, clear of G
    angle_mark(ax, Ar, 0.95, down, down + delta_r, r"$\delta_r$", 1.15)
    for p in (Af, Ar):                                # the wheel planes, to read the angles
        for sign in (1, -1):
            d = up + (delta_f if p is Af else delta_r)
            ax.plot(*np.column_stack([p, p + sign * (0.95 if sign < 0 and p is Ar else 0.6)
                                      * unit(d)]), color="black",
                    lw=LW * 0.5, zorder=3)

    # dimensions along the body (right of it) and e (left of it)
    x0 = width / 2
    dimension(ax, (x0, -b), (x0, a), -0.75, r"$\ell$", 0.25)
    dimension(ax, (x0, 0.0), (x0, a), -0.35, r"$a$", 0.22)
    dimension(ax, (x0, -b), (x0, 0.0), -0.35, r"$b$", 0.22)
    dimension(ax, (-0.55, -e), (-0.55, 0.0), 0.0001, "", 0.0)
    ax.text(-0.7, -e / 2, r"$e$", ha="right", va="center")

    ax.set_xlim(I[0] - 0.4, width / 2 + 1.4)
    ax.set_ylim(-length / 2 - 0.6, length / 2 + 0.45)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"four_wheel_steering.{ext}"), dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"beta {math.degrees(beta):.1f} deg, delta_f {math.degrees(delta_f):.1f}, "
          f"delta_r {math.degrees(delta_r):.1f} at R_2 {R2} m; "
          f"{os.path.join(OUT_DIR, 'four_wheel_steering.pdf')}")


if __name__ == "__main__":
    main()
