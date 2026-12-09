"""Appendix figure: the site with every recorded run, per set.

    python -m figures.appendix.site_overview
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.paper.lateral_deviation import frame, pt_per_m_of
from figures.recorded import runs
from figures.style import OUT_DIR
from shuttle_sim.world.map import load_map

GROUPS = {"calibration (35 runs)": (("calibration",), "#0072b2"),
          "validation, vehicles (10 runs)": (("validation_vehicles",), "#f2c200"),
          "validation, VRUs (27 runs)": (("validation_vrus",), "#e0282e")}   # blue, yellow, red: three distinct hues
MARGIN_M = 15.0
PARKING_MARKS = 10                 # an island with this many painted marks is a parking lot
WIDTH_IN = 6.0
LINE_WIDTHS = (4.2, 2.6, 1.1)       # per set, widest first (drawn underneath)
TITLE_SPAN = 0.96                   # the title lines' width, as a share of the map's
HEAD_IN = 0.55                     # the title above the map


def _patch(geom, **kw):
    """A shapely (multi)polygon as one matplotlib patch, holes kept (even-odd orientation)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    from shapely.geometry.polygon import orient
    verts, codes = [], []
    for p in getattr(geom, "geoms", [geom]):
        p = orient(p, 1.0)                        # exterior counter-clockwise, holes clockwise
        for ring in [p.exterior] + list(p.interiors):
            r = np.asarray(ring.coords)
            verts += list(r)
            codes += [Path.MOVETO] + [Path.LINETO] * (len(r) - 2) + [Path.CLOSEPOLY]
    return PathPatch(Path(verts, codes), **kw)


def draw_site(ax, city_map, pt_per_m: float, light: bool = False) -> None:
    """The site as vectors, styled as the paper's maps: grass, sidewalks, the road surface built
    curb-first, its border and the curbs dark gray, the map's
    painted markings white."""
    from figures.draw.road_surface import road_surface_curbed
    from figures.paper.lane_graph import draw_real_marks
    from figures.style import MAP_ASPHALT, MAP_GRASS, MAP_CURB, MAP_MARKING, MAP_PAVEMENT
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    if light:      # white roads, black markings
        MAP_ASPHALT, MAP_MARKING, MAP_PAVEMENT = "#ffffff", "#2b2b2b", "#e4e3de"
        MAP_GRASS = "#c8c8c8"
    ax.set_facecolor(MAP_GRASS)
    walks = []
    for lane in city_map.lanes_of_type("Sidewalk", "Raised Median"):
        if len(lane.left) >= 2 and len(lane.right) >= 2:
            q = Polygon(np.vstack([lane.left, np.asarray(lane.right)[::-1]]))
            walks.append(q if q.is_valid else q.buffer(0))
    ax.add_patch(_patch(unary_union(walks), facecolor=MAP_PAVEMENT, edgecolor="none",
                        zorder=0))
    surface = road_surface_curbed(city_map)
    ax.add_patch(_patch(surface, facecolor=MAP_ASPHALT, edgecolor=MAP_CURB, linewidth=0.6,
                        zorder=1))
    # islands holding many painted marks are parking lots (their stalls): paved, light gray
    from figures.draw.opendrive_marks import marks
    from shapely.geometry import Point
    painted = [Point(np.asarray(line).mean(axis=0)) for line, kind in marks()
               if kind != "curb"]
    for poly in getattr(surface, "geoms", [surface]):
        for ring in poly.interiors:
            island = Polygon(ring)
            if sum(island.contains(q) for q in painted) >= PARKING_MARKS:
                ax.add_patch(_patch(island, facecolor=MAP_PAVEMENT, edgecolor="none",
                                    zorder=0.5))
    for lane in city_map.lanes_of_type("Curb"):
        if len(lane.left) >= 2 and len(lane.right) >= 2:
            ring = np.vstack([lane.left, np.asarray(lane.right)[::-1]])
            ax.fill(*ring.T, facecolor=MAP_CURB, edgecolor=MAP_CURB, linewidth=0.3, zorder=1.5)
    draw_real_marks(ax, lambda line: np.asarray(line), 1e9, MAP_MARKING, pt_per_m)


def main() -> None:
    city_map = load_map()
    drives = {}
    for label, (splits, _) in GROUPS.items():
        drives[label] = []
        for split in splits:
            drives[label] += [r["xy"] for r in runs(split)]
    # the whole site: every lane of the map
    pts = np.vstack([lane.centerline for lane in city_map.lanes.values()
                     if len(lane.centerline)])
    x0, y0 = pts.min(axis=0) - MARGIN_M
    x1, y1 = pts.max(axis=0) + MARGIN_M
    map_h = WIDTH_IN * (y1 - y0) / (x1 - x0)
    height_in = map_h + HEAD_IN
    fig = plt.figure(figsize=(WIDTH_IN, height_in))
    ax = fig.add_axes((0, 0, 1, map_h / height_in))
    n_runs = sum(len(v) for v in drives.values())
    titles = [fig.text(0.5, 1 - 0.36 * HEAD_IN / height_in,
                       "ZalaZONE proving ground, Smart City module (Zalaegerszeg, Hungary)",
                       ha="center", va="center", fontsize=9.5, fontweight="bold"),
              fig.text(0.5, 1 - 0.76 * HEAD_IN / height_in,
                       f"OpenDRIVE map of the site with the {n_runs} recorded shuttle runs used "
                       "(EasyMile EZ10, 2023)", ha="center", va="center", fontsize=8.5)]
    # both lines as wide as the map (it spans the figure), less a small margin
    renderer = fig.canvas.get_renderer()
    for text in titles:
        for _ in range(3):                         # text width is not quite linear in its size
            width = text.get_window_extent(renderer).width / fig.dpi
            text.set_fontsize(text.get_fontsize() * (TITLE_SPAN * WIDTH_IN) / width)
    frame(ax, (x0, y0, x1, y1))
    draw_site(ax, city_map, pt_per_m_of(ax, x1 - x0), light=True)
    # first set widest underneath, so every set stays visible
    for g, (label, (_, color)) in enumerate(GROUPS.items()):
        for k, xy in enumerate(drives[label]):
            ax.plot(*xy.T, color=color, linewidth=LINE_WIDTHS[g], alpha=1.0, zorder=5 + g,
                    solid_capstyle="round", label=label if k == 0 else None)
            ax.plot(*xy[0], "o", color=color, markersize=3.5, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=9)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", color="none", markerfacecolor="#52514e",
                              markeredgecolor="white", markeredgewidth=0.5, markersize=5))
    labels.append("start of a run")
    leg = ax.legend(handles, labels, loc="upper left", fontsize=8, frameon=True,
                    framealpha=0.9, edgecolor="none", title="recorded drives",
                    title_fontsize=8)
    leg.set_zorder(10)
    # scale bar and the local frame's axes (x east, y north), bottom right, on white
    from matplotlib.patches import Rectangle
    bx, by = x1 - 88.0, y0 + 12.0
    ax.add_patch(Rectangle((bx - 6, by - 8), 88, 40, facecolor="white", alpha=0.9,
                           edgecolor="none", zorder=9))
    ax.plot([bx, bx + 50], [by, by], color="black", linewidth=2, zorder=10)
    for x in (bx, bx + 50):
        ax.plot([x, x], [by - 1.5, by + 1.5], color="black", linewidth=1, zorder=10)
    ax.text(bx + 25, by + 3, "50 m", ha="center", va="bottom", fontsize=8, zorder=10)
    ox, oy, arm = bx + 56, by + 10, 12.0
    for dx, dy, name, ha, va in ((arm, 0, "x (east)", "left", "center"),
                                 (0, arm, "y (north)", "center", "bottom")):
        ax.annotate("", xy=(ox + dx, oy + dy), xytext=(ox, oy), zorder=10,
                    arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1))
        ax.text(ox + dx * 1.08, oy + dy * 1.08, name, ha=ha, va=va, fontsize=7, zorder=10)
    # coordinates of the local frame [m] along the left and bottom edges
    tick = dict(fontsize=8, color="#222222", zorder=10,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=0.6))
    for v in np.arange(np.ceil(x0 / 100) * 100, x1, 100):
        ax.plot([v, v], [y0, y0 + 7], color="black", linewidth=1.2, zorder=10)
        ax.text(v, y0 + 8, f"{v:.0f}", ha="center", va="bottom", **tick)
    for v in np.arange(np.ceil(y0 / 100) * 100, y1 - 60, 100):
        ax.plot([x0, x0 + 7], [v, v], color="black", linewidth=1.2, zorder=10)
        ax.text(x0 + 8, v, f"{v:.0f}", ha="left", va="center", **tick)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"site_overview.{ext}"),
                    dpi=300)


if __name__ == "__main__":
    main()
