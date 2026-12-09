"""Appendix figure: the runs through the junction turn on the map and their speed along it.

    python -m figures.appendix.junction_turn
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.appendix.turn_runs import along
from figures.appendix.turn_selection import CATEGORY, FREE
from common.params import load_params
from figures.style import OUT_DIR
from figures.style import COLUMN_W, GRID, INK
from shuttle_sim.world.scenario import excluded
from figures.style import GROUPS
from fitting.speed_profile.fit import planned_path
from shuttle_sim.config import SimConfig
from shuttle_sim.planning.speed_profile import SpeedProfile
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.world.map import load_map
from shuttle_sim.world.scenario import list_scenarios, load_scenario


MAP_MARGIN_M = 6.0
TURN_HL = "#f7b6d2"        # the turn, light pink on the map and in the speed panel


def main() -> None:
    cfg = SimConfig()
    graph = build_lane_graph(load_map())
    back = load_params("vehicle")["no_slip_behind_gps_m"]
    sets = [(label.split(" (")[0], splits, color) for label, (splits, color) in GROUPS.items()]
    names = [(n, sp, lab, col) for lab, splits, col in sets for sp in splits
             for n in list_scenarios(sp) if n.startswith(CATEGORY) and excluded(n) is None]
    path = planned_path(load_scenario(*names[0][:2]), cfg, graph)
    profile = SpeedProfile(path, cfg.speed_profile, load_params("speed_profile"))

    city_map = load_map()
    tracks = []
    for name, split, lab, col in names:
        ego = load_scenario(name, split).recorded_ego
        xy = np.column_stack([ego.x - back * np.cos(ego.yaw), ego.y - back * np.sin(ego.yaw)])
        tracks.append(xy)
    # map turned a quarter: (x, y) -> (-y, x)
    turn = lambda xy: np.column_stack([-np.asarray(xy)[:, 1], np.asarray(xy)[:, 0]])
    every = turn(np.vstack(tracks + [np.column_stack([path.x, path.y])]))
    lo, hi = every.min(0) - MAP_MARGIN_M, every.max(0) + MAP_MARGIN_M
    map_h = COLUMN_W * (hi[1] - lo[1]) / (hi[0] - lo[0])
    fig = plt.figure(figsize=(COLUMN_W, map_h + 2.4), layout="constrained")
    mx, ax = fig.subplots(2, 1, height_ratios=[map_h, 2.4])
    from figures.appendix.site_overview import draw_site
    draw_site(mx, city_map, 72 * COLUMN_W / (hi[0] - lo[0]), light=True)
    from matplotlib.transforms import Affine2D
    quarter = Affine2D().rotate_deg(90)
    for artist in mx.patches + mx.lines + mx.collections:
        artist.set_transform(quarter + mx.transData)
    mx.set_xlim(lo[0], hi[0])
    mx.set_ylim(lo[1], hi[1])
    mx.set_aspect("equal")
    mx.set_xticks([])
    mx.set_yticks([])
    for a, b in profile.turns:          # the turn on the map, as in the speed panel
        k = slice(a, b if b is not None else len(path.s))
        q = turn(np.column_stack([path.x[k], path.y[k]]))
        mx.plot(q[:, 0], q[:, 1], color=TURN_HL, linewidth=9, alpha=1.0,
                solid_capstyle="butt", zorder=4)
    for d in np.arange(0, path.s[-1], 20.0):     # the distance along the route, as on the x-axis
        i = int(np.searchsorted(path.s, d))
        (px, py), = turn([[path.x[i], path.y[i]]])
        mx.plot(px, py, "o", color=INK, markersize=2.2, zorder=7)
        mx.annotate(f"{d:.0f} m", (px, py), xytext=(0, 4), ha="center", textcoords="offset points",
                    fontsize=6, color=INK, zorder=7)
    for xy, (name, split, lab, col) in zip(tracks, names):
        xy = turn(xy)
        mx.plot(xy[:, 0], xy[:, 1], color=col, linewidth=1.8,
                zorder=5 if lab.startswith("calibration") else 4.5)   # solid, no mixed colors
    # the runs shown, by name, in the grass block above the route, per set in its color
    rows = []
    for lab, col in dict.fromkeys((lab, col) for _, _, lab, col in names):
        rows.append((lab.split(",")[0], col, "bold"))     # the set: its color as a swatch
        rows += [(n.split("/")[1], None, "normal") for n, _, l, _ in names if l == lab]
    half = (len(rows) + 1) // 2
    for c, column in enumerate((rows[:half], rows[half:])):
        for r, (text, col, weight) in enumerate(column):
            x, y = 0.04 + 0.42 * c, 0.9 - 0.06 * r
            if col is not None:
                mx.plot([x, x + 0.035], [y - 0.022] * 2, color=col, linewidth=1.8,
                        transform=mx.transAxes, zorder=8, solid_capstyle="butt")
                x += 0.045
            mx.text(x, y, text, transform=mx.transAxes, fontsize=5.5, color=INK,
                    fontweight=weight, va="top", zorder=8)
    for a, b in profile.turns:
        ax.axvspan(path.s[a], path.s[b] if b is not None else path.s[-1], color=TURN_HL, alpha=0.45, lw=0, zorder=0)
    counts = {}
    for name, split, lab, col in names:
        ego = load_scenario(name, split).recorded_ego
        xy = np.column_stack([ego.x - back * np.cos(ego.yaw), ego.y - back * np.sin(ego.yaw)])
        free = FREE in name
        key = (lab, col, free)
        counts[key] = counts.get(key, 0) + 1
        ax.plot(along(path, xy), np.asarray(ego.speed), color=col, linewidth=0.9, alpha=0.8, zorder=3)
    per_set = {}
    for (lab, col, free), n in counts.items():
        per_set[(lab, col)] = per_set.get((lab, col), 0) + n
    handles = [plt.Line2D([], [], color=col, linewidth=0.9, label=f"{lab} ({n})")
               for (lab, col), n in per_set.items()]
    ax.set_xlim(0, path.s[-1])
    ax.set_ylim(0, 6)
    ax.set_xlabel("distance along the route (m)")
    ax.set_ylabel("speed (m/s)")
    ax.grid(color=GRID, linewidth=0.5)
    ax.tick_params(which="both", top=False, right=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    leg = ax.legend(handles=handles, loc="upper right", ncol=1, frameon=False, handlelength=1.6,
                    borderaxespad=0.2, columnspacing=1.0, title="runs through the junction",
                    alignment="left")
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"junction_turn.{ext}"), dpi=300)
    print(counts)


if __name__ == "__main__":
    main()
