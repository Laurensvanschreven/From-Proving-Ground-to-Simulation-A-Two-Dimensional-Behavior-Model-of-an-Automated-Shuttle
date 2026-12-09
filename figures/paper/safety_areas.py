"""Paper figure: the safety corridor and the outer area around the shuttle, to scale.

    python -m figures.paper.safety_areas
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

from figures.draw.vehicle_outline import draw_outline
from figures.paper.four_wheel_steering import COLUMN_IN, LW

from common.params import load_params
from figures.style import OUT_DIR

BEHIND_M, AHEAD_M = 0.8, 5.5   # path drawn behind the vehicle; room beyond the outer area for the legend
# sans-serif, as the map figures
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "mathtext.fontset": "dejavusans", "font.size": 8, "pdf.fonttype": 42})
COLOR = {"envelope": "#8f0d14", "outer": "#eda100"}
MUTED = "#52514e"


def tint(color: str, share: float = 0.18) -> tuple[float, float, float]:
    """A light, opaque version of `color` (`share` of it over white): flat fills, so the
    corridor shows its own color where it lies on the outer area."""
    r, g, b, _ = to_rgba(color)
    return tuple(1 - share + share * c for c in (r, g, b))


def areas(v: float) -> dict[str, tuple[float, float, float]]:
    """(from x, to x, half width) of each area, x from the vehicle's front at speed v."""
    c, o, veh = load_params("safety_corridor"), load_params("outer_area"), load_params("vehicle")
    half = veh["width_m"] / 2
    corridor = c["reach_m"] + c["headway_s"] * v + v ** 2 / (2 * c["stopping_decel_mps2"])
    return {"envelope": (-veh["length_m"], corridor, half + c["beside_m"]),
            "outer": (-o["behind_m"], o["reach_m"] + o["headway_s"] * v, half + o["beside_m"])}


def main() -> None:
    veh = load_params("vehicle")
    v = load_params("speed_profile")["cruise_kmh"] / 3.6
    at_speed, at_rest = areas(v), areas(0.0)
    x0 = -veh["length_m"] - BEHIND_M
    x1 = at_speed["outer"][1] + AHEAD_M

    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.1))
    # the planned path: dash-dotted, as the vehicle's axis in the vehicle-model figure
    path_end = at_speed["outer"][1] + 0.6           # stops short of the legend
    ax.plot([x0, path_end], [0, 0], color="black", lw=LW * 0.7, ls=(0, (8, 2, 1, 2)), zorder=3.5)
    # the areas: a light flat tint with an outline in their color
    for name, z in (("outer", 2), ("envelope", 3)):
        color = COLOR[name]
        a, b, h = at_speed[name]
        ax.add_patch(Rectangle((a, -h), b - a, 2 * h, facecolor=tint(color), edgecolor="none",
                               zorder=z))
        ax.add_patch(Rectangle((a, -h), b - a, 2 * h, facecolor="none", edgecolor=color,
                               lw=LW, zorder=z + 0.1))
        _, b0, _ = at_rest[name]                       # its front edge at standstill
        ax.plot([b0, b0], [-h, h], color=color, lw=LW * 0.9, ls=(0, (2, 1.5)), zorder=z + 0.2)
    # the vehicle, white inside, over the areas; the direction of motion ahead of it
    draw_outline(ax, (-veh["length_m"] / 2, 0.0), veh["length_m"], veh["width_m"],
                 heading="right", lw=LW * 1.2, zorder=5, fill="white")
    ax.add_patch(FancyArrowPatch((0.15, 0.0), (2.9, 0.0), arrowstyle="-|>", mutation_scale=7,
                                 color="black", lw=1.0, zorder=8))
    ax.text(1.0, 0.12, "$v$", ha="center", va="bottom", zorder=8)

    # legend on the right
    edge = plt.Line2D([], [], color=MUTED, lw=LW * 0.9, ls=(0, (2, 1.5)))
    handles = [Patch(facecolor=tint(COLOR["envelope"]), edgecolor=COLOR["envelope"], lw=LW,
                     label="safety corridor:\nemergency brake"),
               Patch(facecolor=tint(COLOR["outer"]), edgecolor=COLOR["outer"], lw=LW,
                     label="outer area:\nslow down"),
               plt.Line2D([], [], color=COLOR["envelope"], lw=LW * 0.9, ls=(0, (2, 1.5)),
                          label="front edge at $v{=}0$"),
               plt.Line2D([], [], color="black", lw=LW * 0.7, ls=(0, (8, 2, 1, 2)),
                          label="planned path")]
    ax.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 0.5), fontsize=7,
              frameon=True, framealpha=0.85, edgecolor="none", facecolor="white",
              handlelength=1.6, handletextpad=0.5, labelspacing=0.45, borderpad=0.4)

    outer_h = at_speed["outer"][2]
    ax.set_xlim(x0, x1)
    ax.set_ylim(-outer_h - 0.05, outer_h + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"safety_areas.{ext}"), dpi=300, bbox_inches="tight",
                    pad_inches=0.02)
    print(f"v = {v:.2f} m/s: envelope {at_speed['envelope'][1]:.2f} m ahead "
          f"({at_rest['envelope'][1]:.2f} at rest), outer area {at_speed['outer'][1]:.2f} m "
          f"({at_rest['outer'][1]:.2f}); half widths {at_speed['envelope'][2]:.2f}, "
          f"{at_speed['outer'][2]:.2f} m")


if __name__ == "__main__":
    main()
