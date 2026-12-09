"""Paper figure: a route found on the lane graph.

    python -m figures.paper.lane_graph
"""
import dataclasses
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scipy.spatial import cKDTree

from common.geometry import points_at, project, resample
from common.params import load_params
from shuttle_sim.config import SimConfig
from shuttle_sim.planning.path.path_builder import build_path
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.planning.route.search import plan_route
from shuttle_sim.planning.route.snap import snap
from shuttle_sim.world.map import load_map
from shuttle_sim.world.scenario import load_scenario
from figures.style import OUT_DIR

RUN, SPLIT = "parallel/parallel_077", "calibration"
CENTER_LANE = "added:lane_change_south_back"    # the stretch around this lane change
ROUTE, INK = "#ff2d2d", "#0b0b0b"
GRASS, ASPHALT, PAVEMENT, MARKING = "#cfdcbd", "#5c5d61", "#c9c8c2", "#f4f4f0"
ALONG_SHARE = 0.9                    # along_runs: this share of a line along the way keeps it
YELLOW_MARKING = "#f2c200"           # the map's few yellow lines
LINE = "#52514e"                    # the schematic's road edge
BOUNDARY = "#000000"                # the road's edge
SHARED_EDGE_M = 0.4                 # two lanes' edges this close are the same line
START, GOAL = "#17a34a", "#d7191c"
# bright on the asphalt, without the route's red; neighboring segments differ
SEGMENTS = ("#ffc20a", "#56b4e9", "#3ddc97", "#ff9ecb", "#c6a8ff", "#ffffff")
# on white: Okabe-Ito without its red
SCHEMATIC_SEGMENTS = ("#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9", "#7b4fc0")
NEIGHBOR_M = 6.0                   # segments this close get different colors
WIDTH_IN = 3.45                     # one column
LONG_M, WIDE_M = 160.0, 56.0        # the stretch shown
UP_M = 5.0                          # the view moved up from the route, the road in the middle
ROUTE_HALF_M = 62.0                 # start and goal this far along the drive from its middle
SHADE_M = 3.0                       # the route's shade, as wide as a lane
ARROW_EVERY_M = 24.0
LEFT_OUT = ()                       # segments not drawn, by their number in lane_graph_numbered


JUNCTION_STRAIGHT_DEG = 20.0   # a junction lane turning less than this is drawn as a road
DRIVEN_LANES = ("Driving", "Parking")


def _turn_deg(centerline: np.ndarray) -> float:
    """How far a lane turns from its start to its end [deg]."""
    if len(centerline) < 2:
        return 0.0
    a, b = centerline[1] - centerline[0], centerline[-1] - centerline[-2]
    return abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)))


def colors_of(lines: dict[str, np.ndarray], palette: tuple) -> dict[str, str]:
    """Per segment a color no segment within NEIGHBOR_M has, longest segments first."""
    dense = {k: resample(line, 1.0) for k, line in lines.items()}
    chosen = {}
    for k in sorted(dense, key=lambda k: -len(dense[k])):
        near = {chosen[o] for o in chosen
                if np.linalg.norm(dense[k][:, None] - dense[o][None], axis=2).min() < NEIGHBOR_M}
        chosen[k] = next((c for c in palette if c not in near), palette[len(chosen) % 6])
    return chosen


def driven(lane) -> np.ndarray:
    """The lane's overall direction of travel."""
    c = lane.centerline if lane.travel_direction != "Backward" else lane.centerline[::-1]
    return c[-1] - c[0]


def markings(city_map, flat, reach: float, straight_junctions: bool = False) -> list[tuple]:
    """Lane-edge markings inferred from the lanes: dashed, double or solid."""
    def stretch(j) -> bool:
        return straight_junctions and all(
            _turn_deg(city_map.lanes[k].centerline) < JUNCTION_STRAIGHT_DEG
            for k in j.lane_ids if k in city_map.lanes)
    in_junction = {k for j in city_map.junctions.values() if not stretch(j) for k in j.lane_ids}
    lanes = [lane for lane in city_map.lanes_of_type("Driving")
             if lane.lane_id not in in_junction and not lane.lane_id.startswith("added")
             and np.abs(flat(lane.centerline)).min(axis=0).max() < reach]
    edges = [(lane, edge) for lane in lanes for edge in (lane.left, lane.right)
             if len(edge) >= 2]
    trees = [cKDTree(resample(edge, 1.0)) for _, edge in edges]
    out = []
    for lane, edge in edges:
        dense = resample(edge, 1.0)
        kind = "edge"
        for j, (other, _) in enumerate(edges):
            if other is lane or np.median(trees[j].query(dense)[0]) > SHARED_EDGE_M:
                continue
            kind = "dashed" if driven(lane) @ driven(other) > 0 else "double"
            break
        out.append((flat(edge), kind))
    return out


def draw_lines(ax, city_map, flat, reach: float, color: str,
               straight_junctions: bool = False) -> None:
    for line, kind in markings(city_map, flat, reach, straight_junctions):
        if kind == "dashed":
            ax.plot(*line.T, color=color, linewidth=0.5, linestyle=(0, (6, 9)), zorder=2)
        else:
            ax.plot(*line.T, color=color, linewidth=0.9 if kind == "double" else 0.5, zorder=2)


def draw_curbs(ax, city_map, flat, reach: float) -> None:
    """The road's edge, nothing else."""
    for lane in city_map.lanes_of_type("Curb"):
        if len(lane.left) >= 2 and len(lane.right) >= 2:
            ring = flat(np.vstack([lane.left, lane.right[::-1]]))
            if np.abs(ring).min(axis=0).max() < reach:
                ax.fill(*ring.T, facecolor=LINE, edgecolor=LINE, linewidth=0.3, zorder=1)


def along_runs(line: np.ndarray, max_deg: float, way: np.ndarray | None = None) -> list[np.ndarray]:
    """The line if nearly all of it runs within max_deg of the shuttle's way, else nothing."""
    d = np.diff(line, axis=0)
    length = np.hypot(d[:, 0], d[:, 1])
    if way is not None and len(way) >= 2:
        mid = (line[1:] + line[:-1]) / 2
        nearest = np.argmin(np.linalg.norm(mid[:, None] - way[None, :-1], axis=2), axis=1)
        direction = np.diff(way, axis=0)[nearest]
        angle = np.arctan2(np.abs(np.cross(direction, d)), np.abs((direction * d).sum(axis=1)))
    else:
        angle = np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0]))
    ok = np.degrees(angle) <= max_deg
    return [line] if length.sum() > 0 and length[ok].sum() >= ALONG_SHARE * length.sum() else []


def draw_real_marks(ax, flat, reach: float, color: str, pt_per_m: float,
                    along_deg: float | None = None, way: np.ndarray | None = None) -> None:
    """Road markings of the OpenDRIVE map at painted width; with along_deg only lane lines
    along the shuttle's way."""
    from figures.draw.opendrive_marks import marks
    width = max(0.15 * pt_per_m, 0.4)
    dash = (0, (3 * pt_per_m / width, 6 * pt_per_m / width))     # in line widths
    for line, kind in marks():
        line = flat(line)
        if kind == "curb" or np.abs(line).min(axis=0).max() > reach:
            continue
        c = YELLOW_MARKING if kind.startswith("yellow") else color
        if kind == "zebra":
            ax.fill(*line.T, facecolor=color, edgecolor="none", zorder=2)
        elif kind == "painted" and len(line) > 3:        # an outline: a painted area
            ax.fill(*line.T, facecolor=c, edgecolor="none", zorder=2)
        elif kind == "painted":                           # a line, as wide as a stop line
            ax.plot(*line.T, color=c, linewidth=max(0.3 * pt_per_m, 0.8),
                    solid_capstyle="butt", zorder=2)
        else:
            for part in along_runs(line, along_deg, way) if along_deg is not None else [line]:
                ax.plot(*part.T, color=c, linewidth=width, solid_capstyle="butt", zorder=2,
                        linestyle=dash if "broken" in kind and "solid" not in kind else "-")


FILL_STEP_M = 0.1                    # road_fill's grid ...
WALL_CELLS = 5                       # ... the curbs thickened by this many cells (small gaps shut)
FILL_REACH_M = 0.8                   # ... and filled at most this far from a lane or junction


def road_fill(ax, city_map, flat, reach: float, color: str, driven: tuple,
              vector_edge: str | None = None, edge_width: float = 0.6) -> None:
    """Asphalt as one area bounded by the curbs, filled on a grid."""
    from matplotlib.path import Path as MplPath
    from scipy.ndimage import binary_dilation, distance_transform_edt, label
    n = int(2 * reach / FILL_STEP_M)
    axis = np.linspace(-reach, reach, n)
    gx, gy = np.meshgrid(axis, axis)
    cells = np.column_stack([gx.ravel(), gy.ravel()])

    def raster(rings) -> np.ndarray:
        mask = np.zeros(n * n, dtype=bool)
        for ring in rings:
            if len(ring) < 3 or np.abs(ring).min(axis=0).max() > reach:
                continue
            lo, hi = ring.min(axis=0), ring.max(axis=0)
            box = np.all((cells >= lo) & (cells <= hi), axis=1)
            mask[box] |= MplPath(ring).contains_points(cells[box])
        return mask.reshape(n, n)

    def rings_of(lanes) -> list[np.ndarray]:
        return [flat(np.vstack([lane.left, lane.right[::-1]])) for lane in lanes
                if len(lane.left) >= 2 and len(lane.right) >= 2]

    walls = binary_dilation(raster(rings_of(city_map.lanes_of_type("Curb"))),
                            iterations=WALL_CELLS)
    seeds = raster(rings_of(city_map.lanes_of_type(*driven))
                   + [flat(r) for j in city_map.junctions.values() for r in j.outlines])
    regions, _ = label(~walls)
    road = np.isin(regions, np.unique(regions[seeds & ~walls])) & (regions > 0)
    # only the slivers next to the lanes: a fill that leaks through a gap in a curb stops here
    road &= distance_transform_edt(~seeds) * FILL_STEP_M <= FILL_REACH_M
    road |= seeds
    if vector_edge is not None:
        # smooth vector outlines with an edge all round
        from scipy.ndimage import gaussian_filter
        soft = gaussian_filter(road.astype(float), sigma=1.2)
        ax.contourf(axis, axis, soft, levels=[0.5, 2.0], colors=[color], zorder=-1,
                    antialiased=True)
        ax.contour(axis, axis, soft, levels=[0.5], colors=[vector_edge], linewidths=edge_width,
                   zorder=2)
        return
    image = np.zeros((n, n, 4))
    image[road] = matplotlib.colors.to_rgba(color)
    ax.imshow(image, extent=(-reach, reach, -reach, reach), origin="lower", zorder=-1,
              interpolation="nearest")


def draw_road(ax, city_map, flat, reach: float, asphalt: str = ASPHALT,
              curb_zorder: float = 8, curb: str = BOUNDARY, curb_width: float = 0.8,
              marking: str = MARKING, pavement: str = PAVEMENT,
              whole_road: bool = False, pt_per_m: float | None = None,
              along_deg: float | None = None, way: np.ndarray | None = None,
              grass: str = GRASS, curb_as_line: bool = False,
              vector_edge: str | None = None) -> None:
    """Asphalt, sidewalks, curbs and lane markings."""
    ax.set_facecolor(grass)
    driven = (*DRIVEN_LANES, "Restricted", "Shoulder") + (("Biking", "Special 1")
                                                          if whole_road else ())
    if whole_road:
        # the road up to the curbs: everything reachable from the lanes without crossing a curb
        road_fill(ax, city_map, flat, reach, asphalt, driven, vector_edge=vector_edge,
                  edge_width=curb_width)
        for junction in city_map.junctions.values():
            for ring in junction.outlines:
                ring = flat(ring)
                if len(ring) >= 3 and np.abs(ring).min(axis=0).max() < reach:
                    ax.fill(*ring.T, facecolor=asphalt, edgecolor=asphalt, linewidth=0.3,
                            zorder=1)
    for lane in city_map.lanes.values():
        if len(lane.left) < 2 or len(lane.right) < 2:
            continue
        ring = flat(np.vstack([lane.left, lane.right[::-1]]))
        if np.abs(ring).min(axis=0).max() > reach:
            continue
        color = (asphalt if lane.lane_type in driven
                  else curb if lane.lane_type == "Curb"
                  else pavement if lane.lane_type in ("Sidewalk", "Raised Median")
                  else None)
        if color == curb and curb_as_line:      # a line of curb_width along it, not its strip
            ax.plot(*flat(lane.centerline).T, color=curb, linewidth=curb_width,
                    solid_capstyle="round", zorder=curb_zorder)
        elif color:
            ax.fill(*ring.T, facecolor=color, edgecolor=color,
                    linewidth=curb_width if color == curb else 0.3,
                    zorder={asphalt: 1, curb: curb_zorder}.get(color, 0))
    if pt_per_m is not None:
        draw_real_marks(ax, flat, reach, marking, pt_per_m, along_deg, way)
    else:
        draw_lines(ax, city_map, flat, reach, marking, straight_junctions=whole_road)


def figure(schematic: bool, name: str, numbered: bool = False,
           one_color: str | None = None) -> None:
    """`one_color`: every lane segment in this color (the minimal version: with `schematic`,
    only the curbs, no asphalt), the segments told apart by their end dots."""
    city_map, cfg = load_map(), SimConfig()
    graph, vehicle = build_lane_graph(city_map), load_params("vehicle")
    scenario = load_scenario(RUN, SPLIT)
    full = plan_route(graph, snap(graph, scenario.start, cfg.route)[0],
                      snap(graph, scenario.goal, cfg.route))
    path = build_path(graph, full, scenario.start, scenario.goal, cfg.path, cfg.smoothing,
                      vehicle, load_params("path"))
    xy = np.column_stack([path.x, path.y])

    # the middle of the stretch, and the drive's direction there
    node_id, start_m = graph.segment_of[CENTER_LANE]
    center = graph.nodes[node_id].centerline
    middle = center[len(center) // 2] if start_m == 0.0 else points_at(center, [start_m + 13.0])[0]
    _, s_mid, _ = project(xy, middle)
    ends = points_at(xy, [s_mid - ROUTE_HALF_M, s_mid + ROUTE_HALF_M])
    heading = math.atan2(*(ends[1] - ends[0])[::-1])
    poses = [dataclasses.replace(scenario.start, x=float(x), y=float(y), yaw=heading)
             for x, y in ends]
    route = plan_route(graph, snap(graph, poses[0], cfg.route)[0], snap(graph, poses[1], cfg.route))

    # turned so the drive runs left to right, the middle at the origin
    turn = np.array([[math.cos(-heading), -math.sin(-heading)],
                     [math.sin(-heading), math.cos(-heading)]])
    flat = lambda line: (np.asarray(line) - middle) @ turn.T

    height_in = WIDTH_IN * WIDE_M / LONG_M
    fig = plt.figure(figsize=(WIDTH_IN, height_in))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    reach = math.hypot(LONG_M, WIDE_M) / 2 + 5.0 + UP_M
    if one_color:                  # white road, the grass and sidewalks of the paper's maps
        draw_road(ax, city_map, flat, reach, asphalt="#ffffff", curb="#4a4a48", curb_width=0.6,
                  curb_as_line=True, curb_zorder=2, marking="#ffffff", pavement="#dededc",
                  grass="#a9c290", whole_road=True)
    elif schematic:
        draw_curbs(ax, city_map, flat, reach)
    else:
        draw_road(ax, city_map, flat, reach)
    palette = SCHEMATIC_SEGMENTS if schematic else SEGMENTS

    pt_per_m = WIDTH_IN * 72.0 / LONG_M
    ax.plot(*flat(route.xy(graph)).T, color=ROUTE, alpha=1.0 if one_color else 0.3 if schematic else 0.75, linewidth=SHADE_M * pt_per_m,
            solid_capstyle="round", zorder=3)
    shown = {}
    for node_id, node in graph.nodes.items():
        line = flat(node.centerline)
        inside = (np.abs(line[:, 0]) < LONG_M / 2 + 2) & (np.abs(line[:, 1] - UP_M) < WIDE_M / 2 + 2)
        if inside.any():
            shown[node_id] = line
    number = {node_id: i for i, node_id in enumerate(shown, 1)}
    shown = {k: line for k, line in shown.items() if number[k] not in LEFT_OUT
             and not (one_color and graph.nodes[k].lane_type == "Parking")}   # minimal: no
    # parking lanes (along the curbs, not connected to the driving network)
    colors = ({k: one_color for k in shown} if one_color else colors_of(shown, palette))
    for node_id, line in shown.items():
        node, color = graph.nodes[node_id], colors[node_id]
        ax.plot(*line.T, color=color, linewidth=1.0, zorder=4)
        ax.plot(*line[[0, -1]].T, "o", color=color, markersize=2.4, zorder=5)
        for s in np.arange(ARROW_EVERY_M / 2, node.length_m - 1.0, ARROW_EVERY_M):
            tail, tip = flat(points_at(node.centerline, [s, s + 1.0]))
            ax.annotate("", xy=tip, xytext=tail, zorder=5, annotation_clip=True,
                        arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32",
                                        color=color, linewidth=0.8, shrinkA=0, shrinkB=0))
    if numbered:                    # to choose LEFT_OUT from
        taken = [flat(route.xy(graph))[0], flat(route.xy(graph))[-1]]
        for node_id, line in shown.items():
            dense = resample(line, 1.0)
            view = dense[(np.abs(dense[:, 0]) < LONG_M / 2 - 3)
                         & (np.abs(dense[:, 1] - UP_M) < WIDE_M / 2 - 2)]
            if len(view):           # where the labels so far are furthest away
                at = view[np.argmax(np.linalg.norm(view[:, None] - np.array(taken)[None],
                                                   axis=2).min(axis=1))]
                taken.append(at)
                ax.text(*at, str(number[node_id]), fontsize=4.5, ha="center", va="center",
                        color=INK, zorder=9, bbox=dict(boxstyle="round,pad=0.12",
                                                       facecolor="white", edgecolor="none"))
    first, last = flat(route.xy(graph))[[0, -1]]
    ax.plot(*first, "o", color=START, markeredgecolor=INK, markeredgewidth=0.5, markersize=5.5,
            zorder=7)
    ax.plot(*last, "o", color=GOAL, markeredgecolor=INK, markeredgewidth=0.5, markersize=5.5,
            zorder=7)
    ax.set_xlim(-LONG_M / 2, LONG_M / 2)
    ax.set_ylim(UP_M - WIDE_M / 2, UP_M + WIDE_M / 2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_linewidth(0.6)

    handles = [plt.Line2D([], [], color=one_color or palette[0], linewidth=1.0, marker="o", markersize=2.4,
                          label="lane segment"),
               plt.Line2D([], [], color=ROUTE if one_color else "#f6b5b5" if schematic else "#d13a3c", linewidth=4,
                          label="route"),
               plt.Line2D([], [], color=START, marker="o", markeredgecolor=INK,
                          markeredgewidth=0.5, markersize=5, linewidth=0, label="start"),
               plt.Line2D([], [], color=GOAL, marker="o", markeredgecolor=INK,
                          markeredgewidth=0.5, markersize=5, linewidth=0, label="goal")]
    legend = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.03), ncol=2,
                       frameon=True, fontsize=6.5, handlelength=1.6, columnspacing=1.2,
                       handletextpad=0.4, borderaxespad=0.0, borderpad=0.4)
    legend.get_frame().update(dict(facecolor="white", edgecolor="none", alpha=0.9))
    legend.set_zorder(10)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=300)


def main() -> None:
    figure(True, "lane_graph")


if __name__ == "__main__":
    main()
