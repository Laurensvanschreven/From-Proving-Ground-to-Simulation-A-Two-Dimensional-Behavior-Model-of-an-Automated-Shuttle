"""Appendix figure: the construction of the speed profile on a hypothetical route through the
site with three turns, in its three steps: set speeds per section, ramps at the recorded rates (lowest in v^2), and
corners rounded at the recorded jerks. Top: the path on the map.

    python -m figures.appendix.speed_profile_steps
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.params import load_params
from figures.appendix.site_overview import draw_site
from common.scenario import Pose
from figures.style import COLUMN_W, GRID, INK, OUT_DIR
from shuttle_sim.planning.path.path_builder import build_path
from shuttle_sim.planning.route.search import plan_route
from shuttle_sim.planning.route.snap import snap
from shuttle_sim.config import SimConfig
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.planning.speed_profile import SpeedProfile, plateau_span
from shuttle_sim.world.map import load_map

STEP, RAMP, JERK, TURN = "#1a1a1a", "#7b2d8e", "#f0a030", "#f7b6d2"
MAP_MARGIN_M = 10.0
# the route: from the middle of one lane-graph node to the middle of another (found by a search
# for a 200-380 m route with three turns, well apart)
START_NODE = "{56366ba2-6e80-3529-8829-bd56e6a39c31}"
GOAL_NODE = "{3800140d-04cb-3111-8dd8-fc435991df27}"


def node_pose(graph, node_id: str) -> Pose:
    c = graph.nodes[node_id].centerline
    i = len(c) // 2
    d = c[min(i + 1, len(c) - 1)] - c[max(i - 1, 0)]
    return Pose(float(c[i, 0]), float(c[i, 1]), float(np.arctan2(d[1], d[0])))


def route_path(cfg, city_map):
    graph = build_lane_graph(city_map)
    start, goal = node_pose(graph, START_NODE), node_pose(graph, GOAL_NODE)
    route = plan_route(graph, snap(graph, start, cfg.route)[0], snap(graph, goal, cfg.route))
    return build_path(graph, route, start, goal, cfg.path, cfg.smoothing, load_params("vehicle"),
                      load_params("path"))


def main() -> None:
    cfg, params = SimConfig(), load_params("speed_profile")
    city_map = load_map()
    path = route_path(cfg, city_map)
    prof = SpeedProfile(path, cfg.speed_profile, params)
    s = path.s
    step = np.full(len(s), params["cruise_kmh"] / 3.6)
    in_turn = np.zeros(len(s), bool)
    spans = []
    for (a, b), kmh in zip(prof.turns, prof.turn_kmh):
        sb = s[b] if b is not None else s[-1]
        lo_, hi_ = plateau_span(s[a], None if b is None else s[b], s[-1], params)
        hi_ = s[-1] if hi_ is None else hi_
        step[(s >= lo_) & (s <= hi_)] = kmh / 3.6
        in_turn |= (s >= s[a]) & (s <= sb)
        spans.append((s[a], sb, kmh))
    step[-1] = 0.0
    envelope = np.sqrt(np.clip(prof.base, 0.0, None))

    lo = np.array([path.x.min(), path.y.min()]) - MAP_MARGIN_M
    hi = np.array([path.x.max(), path.y.max()]) + MAP_MARGIN_M
    map_h = min(COLUMN_W * (hi[1] - lo[1]) / (hi[0] - lo[0]), 2.6)
    fig = plt.figure(figsize=(COLUMN_W, map_h + 2.6), layout="constrained")
    mx, ax = fig.subplots(2, 1, height_ratios=[map_h, 2.6])
    draw_site(mx, city_map, 72 * COLUMN_W / (hi[0] - lo[0]), light=True)
    mx.plot(path.x, path.y, color=INK, linewidth=1.6, zorder=20)
    for a0, b0, _ in spans:
        m = (s >= a0) & (s <= b0)
        mx.plot(path.x[m], path.y[m], color=TURN, linewidth=4.5, zorder=19, solid_capstyle="butt")
    mx.plot(path.x[0], path.y[0], "o", color=INK, markersize=4, zorder=21)
    mx.plot(path.x[-1], path.y[-1], "s", color=INK, markersize=4, zorder=21)
    for d in range(0, int(s[-1]) + 1, 50):          # distance marks, as on the speed axis
        i = int(np.searchsorted(s, d))
        mx.annotate(f"{d}", (path.x[i], path.y[i]), xytext=(4, 4), textcoords="offset points",
                    fontsize=6, zorder=22)
    mx.set_xlim(lo[0], hi[0])
    mx.set_ylim(lo[1], hi[1])
    mx.set_aspect("equal")
    mx.set_xticks([])
    mx.set_yticks([])

    for k, (a0, b0, _) in enumerate(spans):
        ax.axvspan(a0, b0, color=TURN, alpha=0.5, zorder=0, label="turn" if k == 0 else None)
    ax.plot(s, step, color=STEP, linewidth=1.2, label="1. set speeds")
    ax.plot(s, envelope, color=RAMP, linewidth=1.2,
            label="2. ramps at the recorded rates")
    ax.plot(s, prof.static, color=JERK, linewidth=1.6, label="3. corners rounded at the jerks")
    ax.set_xlim(0, s[-1])
    ax.set_ylim(0, 6.2)
    ax.set_xlabel("distance along the path (m)")
    ax.set_ylabel("speed (m/s)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              fontsize=6.5, columnspacing=1.0, handlelength=1.8)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", top=False, right=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for letter, a_ in zip("ab", (mx, ax)):
        a_.text(0.01, 0.98, f"({letter})", transform=a_.transAxes, ha="left", va="top",
                fontsize=8, fontweight="bold", zorder=30,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"speed_profile_steps.{ext}"), dpi=300)
    print(f"path {s[-1]:.0f} m; turns " + ", ".join(f"{a0:.0f}-{b0:.0f} m at {k:.1f} km/h"
                                                    for a0, b0, k in spans))


if __name__ == "__main__":
    main()
