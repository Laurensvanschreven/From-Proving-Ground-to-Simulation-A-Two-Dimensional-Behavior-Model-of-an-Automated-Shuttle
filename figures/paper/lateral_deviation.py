"""Paper figure: sideways deviation of the simulated from the recorded drive on the site map,
calibration and validation, with the largest deviations zoomed.

    python -m figures.paper.lateral_deviation
"""
import math
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.transforms import Affine2D

from common.geometry import points_at, project, resample, without_repeats
from figures.paper.lane_graph import draw_road
from figures.style import OUT_DIR, MAP_ASPHALT, MAP_GRASS, MAP_CURB, MAP_MARKING, MAP_PAVEMENT
from shuttle_sim.world.map import load_map
from common.params import load_params
from evaluation.__main__ import rows

SETS = {"calibration": ("calibration",), "validation": ("validation",)}
RECORDED, SIMULATED, INK, MUTED = "#000000", "#e0282e", "#0b0b0b", "#52514e"
REC_DASH = (0, (3.0, 1.5))       # the recorded drive dashed in the zooms, as in Fig. 5
STEP_M = 1.0                       # sideways distance measured every this along the drive
LIMIT_M = 0.4                      # color scale, 0 to this (red from here on)
N_ZOOM = 2                         # zoomed places per set
APART_M = 30.0                     # zoomed places at least this far apart
ZOOM_M = 30.0                      # side of a zoom panel
MIN_MAP_M = 120.0                  # side of the square maps at least
MAP_IN, PAD_IN, GAP_IN = 2.26, 0.06, 0.22   # map side, zoom spacing, between the sets (inches)
MARGIN_IN, HEAD_IN, FOOT_IN = 0.04, 0.24, 0.5   # left/right, header, color scale + legend
STRIP_M, STRETCH = 50.0, 3.0       # v3's strips: this much of the drive, sideways stretched
# color scale: blue on the line to red at LIMIT_M
CMAP = LinearSegmentedColormap.from_list(
    "deviation", [(0.0, "#1f5bb5"), (0.35, "#5b6fd6"), (0.6, "#a24bb8"), (0.8, "#d6336c"),
                  (1.0, "#c9221f")])
NORM = Normalize(0.0, LIMIT_M)


def lateral(rec: np.ndarray, sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(points every STEP_M along the recorded drive, signed sideways distance of the simulated
    drive there; NaN where the simulated drive does not lie beside it)."""
    rec, sim = without_repeats(rec), without_repeats(sim)
    pts = resample(rec, STEP_M)
    if len(pts) < 2 or len(sim) < 2:
        return pts, np.full(len(pts), np.nan)
    tangent = np.gradient(pts, axis=0)
    length = float(np.sum(np.linalg.norm(np.diff(sim, axis=0), axis=1)))
    out = np.full(len(pts), np.nan)
    for k, p in enumerate(pts):
        d, s, _ = project(sim, p)
        if 0.5 < s < length - 0.5:
            foot = points_at(sim, s)
            side = tangent[k, 0] * (foot[1] - p[1]) - tangent[k, 1] * (foot[0] - p[0])
            out[k] = np.sign(side) * d
    return pts, out


def load_runs() -> list[dict]:
    """Every evaluated run with its deviation."""
    runs = []
    for set_name, splits in SETS.items():
        for split in splits:
            for r in rows(split):
                pts, off = lateral(r["_rec_xy"], r["_sim"][:, 1:3])
                runs.append(dict(name=r["scenario"].split("/")[-1], set=set_name, pts=pts,
                                 off=off, rec=r["_rec_xy"], sim=r["_sim"][:, 1:3]))
    return runs


def run_mean_median(rs: list[dict]) -> float:
    """The set's median over its runs of each run's mean |sideways deviation| (one value per
    run, as ADE and the result tables summarize; not pooled over the points of all runs)."""
    means = [np.mean(np.abs(r["off"][np.isfinite(r["off"])])) for r in rs
             if np.isfinite(r["off"]).any()]
    return float(np.median(means))


def frame(ax, box) -> None:
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def peaks_of(runs: list[dict]) -> list[tuple]:
    """(|d|, d, place, run) of every run's largest deviation, the largest first."""
    peaks = []
    for run in runs:
        o = run["off"]
        if np.isfinite(o).any():
            k = int(np.nanargmax(np.abs(o)))
            peaks.append((abs(o[k]), o[k], run["pts"][k], run))
    return sorted(peaks, key=lambda x: -x[0])


def chosen_of(peaks: list[tuple], n: int = 2) -> list[tuple]:
    """The `n` largest, at least APART_M apart."""
    chosen = []
    for peak in peaks:
        if all(np.hypot(*(peak[2] - c[2])) > APART_M for c in chosen):
            chosen.append(peak)
        if len(chosen) == n:
            break
    return chosen


def road(ax, city_map, center, reach: float, pt_per_m: float, place: Affine2D | None = None,
         max_cells: int = 800, vector: bool = False) -> None:
    """The road as in the speed examples' maps: mid-gray asphalt with
    white markings, light sidewalks, thin dark curbs, grass around; drawn within `reach` of
    `center`, then turned and stretched by `place` (none: as the map lies)."""
    center = np.asarray(center, dtype=float)
    before = set(ax.get_children())
    # coarser asphalt grid on large maps
    import figures.paper.lane_graph as lgf
    fine, lgf.FILL_STEP_M = lgf.FILL_STEP_M, max(lgf.FILL_STEP_M, 2 * reach / max_cells)
    try:
        draw_road(ax, city_map, lambda line: np.asarray(line) - center, reach,
                  asphalt=MAP_ASPHALT, curb_zorder=3, curb=MAP_CURB, curb_width=0.6,
                  curb_as_line=True, marking=MAP_MARKING, pavement=MAP_PAVEMENT,
                  whole_road=True, pt_per_m=pt_per_m, grass=MAP_GRASS,
                  vector_edge=MAP_CURB if vector else None)
    finally:
        lgf.FILL_STEP_M = fine
    to_axes = (place or Affine2D().translate(*center)) + ax.transData
    for artist in set(ax.get_children()) - before:
        if artist.axes is ax and artist not in (ax.patch, ax.xaxis, ax.yaxis):
            artist.set_transform(to_axes)


def pt_per_m_of(ax, width_m: float) -> float:
    return ax.get_position().width * ax.figure.get_figwidth() * 72.0 / width_m


def overview(ax, runs: list[dict], chosen: list[tuple], box, city_map,
             labels: list[str] | None = None, marks: bool = True) -> None:
    """The site within `box`, every recorded drive colored by the deviation; the chosen places
    circled and labeled `labels` (1, 2, ... by default)."""
    segs, values = [], []
    for run in runs:
        p, o = run["pts"], run["off"]
        for k in range(len(p) - 1):
            if np.isfinite(o[k]) and np.isfinite(o[k + 1]):
                segs.append(p[k:k + 2])
                values.append((o[k] + o[k + 1]) / 2)
    values = np.array(values)
    order = np.argsort(np.abs(values))        # the largest deviations on top
    road(ax, city_map, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
         math.hypot(box[2] - box[0], box[3] - box[1]) / 2 + 5.0, pt_per_m_of(ax, box[2] - box[0]))
    ax.add_collection(LineCollection([segs[i] for i in order],
                                     colors=CMAP(NORM(np.clip(np.abs(values[order]), 0.0, LIMIT_M))),
                                     linewidths=2.0, zorder=4, capstyle="round",
                                     path_effects=[patheffects.Stroke(linewidth=3.0,
                                                                      foreground="white"),
                                                   patheffects.Normal()]))
    for k, (_, _, at, _) in enumerate(chosen if marks else [], 1):   # marks: circled, labeled
        ax.plot(*at, "o", markersize=8, markerfacecolor="none", markeredgecolor=INK,
                markeredgewidth=1.0, zorder=6)
        right = at[0] > box[0] + 0.8 * (box[2] - box[0])    # near the right edge: label left
        ax.annotate(labels[k - 1] if labels else str(k), at, xytext=(-6, 4) if right else (6, 4),
                    textcoords="offset points", fontsize=7.5, ha="right" if right else "left",
                    fontweight="bold", color=INK, zorder=7,     # outlined white over the map
                    path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")])
    frame(ax, box)


def strip(ax, k: int | str, peak: tuple, city_map, legend: bool = False, wrap: int = 14,
          fontsize: float = 5.5, stretch_label: str | None = None,
          length_m: float = STRIP_M, boxes: dict | None = None) -> None:
    """The place as a strip along the drive: length_m of it, the drive pointing up, sideways
    stretched STRETCH times so a deviation of decimeters shows."""
    _, signed, at, run = peak
    rec = run["rec"]
    i = int(np.argmin(np.hypot(*(rec - at).T)))
    d = rec[min(i + 5, len(rec) - 1)] - rec[max(i - 5, 0)]
    heading = math.atan2(d[1], d[0])
    to_strip = (Affine2D().translate(-at[0], -at[1]).rotate(math.pi / 2 - heading)
                .scale(STRETCH, 1.0) + ax.transData)
    w_in, h_in = (ax.get_position().width * ax.figure.get_figwidth(),
                  ax.get_position().height * ax.figure.get_figheight())
    half_w = length_m / 2 * w_in / h_in                 # half the shown width, stretched meters
    r = math.hypot(half_w / STRETCH, length_m / 2)
    road(ax, city_map, at, r + 5.0, h_in * 72.0 / length_m,
         place=Affine2D().rotate(math.pi / 2 - heading).scale(STRETCH, 1.0))
    ax.plot(*rec.T, color=RECORDED, linewidth=1.2, linestyle=REC_DASH, zorder=5.5,
            transform=to_strip)
    ax.plot(*run["sim"].T, color=SIMULATED, linewidth=1.0, zorder=5, transform=to_strip)
    if boxes:   # both shuttles drawn to scale at the largest deviation (stretched with the strip)
        _box_pair(ax, run, at, heading, boxes, to_strip)
    else:
        ax.plot(0.0, 0.0, "o", markersize=6, markerfacecolor="none", markeredgecolor=INK,
                markeredgewidth=0.8, zorder=6)
    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(-length_m / 2, length_m / 2)
    ax.set_xticks([])
    ax.set_yticks([])
    box = dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85)
    name = textwrap.fill(run["name"].replace("_", " "), wrap, break_long_words=False)
    head = (f"$\\bf{{{k}}}$  {abs(signed):.2f} m" if wrap >= 14
            else f"$\\bf{{{k}}}$\n{abs(signed):.2f} m")
    ax.text(0.5, 0.985, f"{head}\n{name}", transform=ax.transAxes,
            ha="center", va="top", fontsize=fontsize, color=INK, zorder=8, bbox=box,
            linespacing=1.0)
    ax.text(0.5, 0.012, stretch_label or f"sideways ×{STRETCH:g}", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=min(5, fontsize), color=INK, zorder=8, bbox=box)
    if legend:                   # the lines' legend, once, where the lines are
        ax.legend(handles=[plt.Line2D([], [], color=RECORDED, linewidth=1.2, linestyle=REC_DASH,
                                      label="recorded"),
                           plt.Line2D([], [], color=SIMULATED, linewidth=1.0,
                                      label="simulated")],
                  loc="lower center", bbox_to_anchor=(0.5, 0.05), fontsize=5,
                  handlelength=1.3, handletextpad=0.4, borderpad=0.3, labelspacing=0.25,
                  frameon=True, framealpha=0.85, edgecolor="none",
                  fancybox=False).set_zorder(9)


def _box_pair(ax, run: dict, at, heading: float, vehicle: dict, transform) -> None:
    """The recorded shuttle's box (black, dashed) at `at` and the simulated one's (red) at the
    nearest point of its drive, each turned with its own drive; the drives are of the no-slip
    reference point, the box centered `center_ahead_of_reference_m` ahead of it."""
    from common.scenario import center_ahead_of_reference_m
    from evaluation.ttc import boxes as corners
    ahead = center_ahead_of_reference_m(vehicle)
    sim = run["sim"]
    j = int(np.argmin(np.hypot(*(sim - at).T)))
    d = sim[min(j + 5, len(sim) - 1)] - sim[max(j - 5, 0)]
    for xy, yaw, color, style in ((np.asarray(at), heading, RECORDED, (0, (2.0, 1.2))),
                                   (sim[j], math.atan2(d[1], d[0]), SIMULATED, "-")):
        c = xy + ahead * np.array([math.cos(yaw), math.sin(yaw)])
        box = corners(c[0], c[1], yaw, vehicle["length_m"], vehicle["width_m"])
        ax.add_patch(plt.Polygon(box, closed=True, facecolor="none", edgecolor=color,
                                 linewidth=0.9, linestyle=style, zorder=6, transform=transform))


FIT_STRIP_IN = 0.55                # the compact figure's strips, wide
FIT_STRIP_M = 70.0                 # and this much of the drive long (zoomed out from STRIP_M)
FIT_FOOT_IN, FIT_TOP_IN = 0.07, 0.05   # frame to the panels below, to the title above
FIT_SIDE_IN = 0.08                 # figure edge to the panels (the frames lie between)
FIT_MARGIN_M = 6.0                 # the compact maps reach this far beside the drives
FIT_KEY_M = 14.0                   # and this much further on the left, room for the key


def figure_fit(runs: list[dict], city_map, height_in: float = 3.0,
               name: str = "lateral_deviation") -> float:
    """Both maps with their zoom strips, cropped to the drives; returns the width (in)."""
    per_set = {s: [r for r in runs if r["set"] == s] for s in SETS}
    chosen = {s: chosen_of(peaks_of(rs), N_ZOOM) for s, rs in per_set.items()}
    map_h = height_in - HEAD_IN - FIT_FOOT_IN - FIT_TOP_IN
    ys = [c[2][1] for ch in chosen.values() for c in ch]
    tall_m = max(np.ptp(ys) + 2 * ZOOM_M, MIN_MAP_M)
    xs = np.concatenate([r["pts"][:, 0] for r in runs])
    wide_m = np.ptp(xs) + 2 * FIT_MARGIN_M + FIT_KEY_M
    cx, cy = (xs.min() + xs.max() - FIT_KEY_M) / 2, (min(ys) + max(ys)) / 2
    map_w = map_h * wide_m / tall_m
    half_w = map_w + N_ZOOM * (FIT_STRIP_IN + PAD_IN)
    width = 2 * FIT_SIDE_IN + 2 * half_w + GAP_IN
    fig = plt.figure(figsize=(width, height_in))

    def axes(x: float, y: float, w: float, h: float):
        return fig.add_axes((x / width, y / height_in, w / width, h / height_in))

    letter = iter("abcdefghijklmnop")
    maps = {}
    for i, (set_name, rs) in enumerate(per_set.items()):
        left = FIT_SIDE_IN + i * (half_w + GAP_IN)
        map_letter = next(letter)
        strip_letters = [next(letter) for _ in range(N_ZOOM)]
        y0 = FIT_FOOT_IN
        maps[set_name] = ax = axes(left, y0, map_w, map_h)
        overview(ax, rs, chosen[set_name],
                 (cx - wide_m / 2, cy - tall_m / 2, cx + wide_m / 2, cy + tall_m / 2), city_map,
                 labels=strip_letters, marks=False)
        # each strip's area on the map
        across_m = FIT_STRIP_M * FIT_STRIP_IN / map_h / STRETCH
        for k, (_, _, at, run) in enumerate(chosen[set_name]):
            rec = run["rec"]
            j = int(np.argmin(np.hypot(*(rec - at).T)))
            d = rec[min(j + 5, len(rec) - 1)] - rec[max(j - 5, 0)]
            heading = math.atan2(d[1], d[0])
            u = np.array([math.cos(heading), math.sin(heading)])
            n = np.array([-u[1], u[0]])
            corner = np.asarray(at) - u * FIT_STRIP_M / 2 - n * across_m / 2
            ax.add_patch(Rectangle(tuple(corner), FIT_STRIP_M, across_m,
                                   angle=math.degrees(heading), rotation_point="xy",
                                   facecolor="none", edgecolor=INK, linewidth=1.0, zorder=6))
            # the letter left of the rectangle's middle (the drives run along the right)
            ax.annotate(strip_letters[k], at, xytext=(-8, 0),
                        textcoords="offset points", fontsize=7.5, ha="right",
                        va="center", fontweight="bold", color=INK, zorder=7,
                        path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")])
        ax.text(0.03, 0.985, f"$\\bf{{({map_letter})}}$", transform=ax.transAxes, ha="left",
                va="top", fontsize=5.5, color=INK, zorder=11,
                bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="none",
                          alpha=0.85))
        for k, peak in enumerate(chosen[set_name]):
            strip(axes(left + map_w + PAD_IN + k * (FIT_STRIP_IN + PAD_IN), y0, FIT_STRIP_IN,
                       map_h), f"({strip_letters[k]})", peak, city_map, wrap=9, fontsize=5, length_m=FIT_STRIP_M,
                  boxes=load_params("vehicle"),
                  stretch_label=f"×{STRETCH:g}")
        # a thin frame around the set, as the histogram figure's
        pad = 0.04
        fig.add_artist(Rectangle(((left - pad) / width, 0.008), (half_w + 2 * pad) / width,
                                 1 - 0.016, transform=fig.transFigure, facecolor="none",
                                 edgecolor=MUTED, linewidth=0.6, zorder=20))
        values = np.concatenate([r["off"][np.isfinite(r["off"])] for r in rs])
        fig.text((left + half_w / 2) / width, (height_in - FIT_TOP_IN - HEAD_IN * 0.32) / height_in,
                 f"$\\bf{{{set_name.capitalize()}}}$", ha="center", va="center", fontsize=7.5)
        fig.text((left + half_w / 2) / width, (height_in - FIT_TOP_IN - HEAD_IN * 0.75) / height_in,
                 f"{len(rs)} runs, median {run_mean_median(rs):.2f} m, "
                 f"max {np.abs(values).max():.2f} m", ha="center", va="center", fontsize=6)
    # the color scale bottom left in the calibration map, on white
    key = maps["calibration"]
    key.add_patch(Rectangle((0.0, 0.0), 0.8, 0.15, transform=key.transAxes,
                            facecolor="white", edgecolor="none", alpha=0.85, zorder=9))
    cax = key.inset_axes((0.06, 0.095, 0.66, 0.022))
    cax.set_zorder(10)
    ticks = np.arange(0.0, LIMIT_M + 1e-9, 0.1)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax,
                       orientation="horizontal")
    bar.ax.tick_params(labelsize=5, length=1.5, pad=1)
    bar.set_ticks(ticks)
    bar.ax.set_xticklabels([f"{v:.1f}" for v in ticks[:-1]] + [f"≥{LIMIT_M:.1f}"])
    bar.ax.xaxis.set_label_position("top")
    bar.set_label("deviation (m)", fontsize=5.5, labelpad=1)
    key.legend(handles=[plt.Line2D([], [], color=RECORDED, linewidth=1.2, linestyle=REC_DASH,
                                   label="recorded"),
                        plt.Line2D([], [], color=SIMULATED, linewidth=1.0, label="simulated")],
               loc="lower center", bbox_to_anchor=(0.4, -0.01), ncol=2, fontsize=5,
               handlelength=1.2, handletextpad=0.3, columnspacing=0.6, borderpad=0.2,
               frameon=False).set_zorder(11)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    return width


def main() -> None:
    figure_fit(load_runs(), load_map(), 3.0)


if __name__ == "__main__":
    main()
