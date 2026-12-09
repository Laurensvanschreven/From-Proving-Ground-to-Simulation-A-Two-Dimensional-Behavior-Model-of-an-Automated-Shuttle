"""Appendix figure: the calibration procedure as a flow diagram. One band per stage, top to
bottom in fitting order; each stage is fitted with the stages above it fixed. Within a stage the
boxes are fitted in parallel, except where an arrow says one fit uses the other (as in fitting/:
the outer-area replay counts the corridor firing, the following gains are simulated with the
MPC). Values taken as given (dimensions, dummy sizes, perception delay), the lane graph and the
controller's limits are left out.

    python -m figures.appendix.calibration_scheme
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from figures.paper.architecture import LIGHT, LW, SMALL, arrow
from figures.style import INK, OUT_DIR

WIDTH_IN = 7.0
X0, X1 = 1.0, 99.0
C0 = 19.0                        # the content starts here; the stage titles left of it
BOX_H, PAD, GAP = 8.0, 1.2, 4.5  # box height, group padding, space between stages

STAGES = [
    ("1", "Vehicle", [("vehicle", "no-slip point,\nsteering limit")], None),
    ("2", "From the\nrecordings", [("speed profile", "cruise and turn speeds,\nrates and jerks"),
                                   ("safety corridor", "emergency\ndeceleration, jerk"),
                                   ("outer area", "slowdown\ndeceleration, jerks"),
                                   ("car following", "minimum gap\nagainst speed"),
                                   ("junction check", "stopping position")], None),
    ("3", "Open-loop\nreplay", [("safety corridor", "corridor size"),
                                ("outer area", "area size"),
                                ("junction check", "conflict zone, commit point,\ndecision delay, waiting time")],
     (0, 1)),
    ("4", "Closed\nloop", [("MPC", "cost weights"),
                           ("car following", "gains for holding\nthe gap")], (0, 1)),
]
WIDTHS = {1: 20.0, 2: 22.0, 3: 22.5, 5: 14.4}    # box width by number of boxes in the stage


def terminal(ax, cx, y, text):
    """A rounded start or end node centred at (cx, y); returns its half height."""
    w, h = 26.0, 4.0
    ax.add_patch(FancyBboxPatch((cx - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=2.0",
                                facecolor="white", edgecolor=INK, lw=LW, zorder=2))
    ax.text(cx, y, text, ha="center", va="center", fontsize=SMALL - 0.5, zorder=3)
    return h / 2


def main() -> None:
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 5.0))
    ax.axis("off")
    cx = (C0 + X1) / 2

    y = -3.0
    half = terminal(ax, cx, y, "recorded calibration runs")
    y -= half
    for k, (num, title, boxes, link) in enumerate(STAGES):
        top = y - GAP
        arrow(ax, [(cx, y), (cx, top)])
        if k:                                    # the border between two stages
            ax.plot([X0, X1], [y - GAP / 2] * 2, color=INK, lw=0.5, ls=(0, (5, 4)), zorder=0.5)
        n, w = len(boxes), WIDTHS[len(boxes)]
        sp = 4.0 if link else 1.5
        row_w = n * w + (n - 1) * sp
        gx = cx - row_w / 2 - PAD
        gh = BOX_H + 2 * PAD
        ax.add_patch(Rectangle((gx, top - gh), row_w + 2 * PAD, gh, facecolor=LIGHT,
                               edgecolor=INK, lw=LW, zorder=1))
        xs = [gx + PAD + i * (w + sp) for i in range(n)]
        by = top - PAD - BOX_H
        for x, (name, text) in zip(xs, boxes):
            ax.add_patch(Rectangle((x, by), w, BOX_H, facecolor="white", edgecolor=INK, lw=0.6,
                                   zorder=2))
            ax.text(x + w / 2, by + BOX_H - 1.8, name, ha="center", va="center",
                    fontsize=SMALL - 1, weight="bold", zorder=3)
            ax.text(x + w / 2, by + (BOX_H - 3.0) / 2, text, ha="center", va="center",
                    fontsize=SMALL - 1.5, zorder=3, linespacing=1.15)
        if link:                                 # one fit in this stage uses the other
            a, b = link
            arrow(ax, [(xs[a] + w, by + BOX_H / 2), (xs[b], by + BOX_H / 2)])
        ax.text(X0, top - gh / 2, f"{num}  {title}", ha="left", va="center", fontsize=SMALL,
                weight="bold", linespacing=1.1)
        y = top - gh

    end = y - GAP
    arrow(ax, [(cx, y), (cx, end)])
    terminal(ax, cx, end - 2.0, "evaluation on held-out runs")

    lo = end - 5.0
    ax.set_xlim(0, 100)
    ax.set_ylim(lo, 0)
    fig.set_size_inches(WIDTH_IN, WIDTH_IN * -lo / 100)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"calibration_scheme.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
