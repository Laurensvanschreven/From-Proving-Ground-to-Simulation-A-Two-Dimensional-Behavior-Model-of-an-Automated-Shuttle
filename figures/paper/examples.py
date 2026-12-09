"""Paper figures: example runs (speed_examples) and failure cases (failure_cases), recorded
against simulated, with a map snapshot of each.

    python -m figures.paper.examples
"""
import functools
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import MaxNLocator, MultipleLocator

from common.params import load_params
from evaluation.__main__ import rows as evaluated
from figures.style import OUT_DIR

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3de"
WIDTH = 7.16                       # two-column paper, inches
SLOWDOWN_S = 5.0                   # the slowdown before a hazard: Δv this long before the brake


def slowdown(r: dict) -> float:
    """Mean simulated - recorded speed over the SLOWDOWN_S before the recorded brake onset."""
    onset = r["_rec_onset"]
    if onset is None:
        return float("nan")
    t = r["_t"]
    keep = (t >= onset - SLOWDOWN_S) & (t <= onset)
    v_sim = np.interp(t[keep], r["_sim"][:, 0], r["_sim"][:, 3], right=0.0)
    return float(np.mean(v_sim - r["_rec_v"][keep]))


def save(fig, name: str, pdf_dpi: int = 200) -> None:
    """`pdf_dpi`: the resolution of the PDF's raster parts (a turned image is resampled to it)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=pdf_dpi if ext == "pdf" else 200)
    plt.close(fig)


EXAMPLES = (   # (split, scenario, title): runs with good agreement, one per kind of drive
    ("calibration", "intersection_yield_arriving_vehicle_left/yield_arriving_vehicle_left_073", "junction"),
    ("calibration", "vehicle_following_emergency_brake/vehicle_following_eb_019", "car following"),
    ("calibration", "cut_in/cut_in_062", "cut-in"),
    ("validation", "pedestrian_crossing/pedestrian_crossing_75_022", "pedestrian crossing"),
)
# snapshot time where the closest approach does not show the interaction
SNAPSHOT_AT = {"car following": 20.0,
               "cyclist following": 22.0,  # mid-run, behind the moving cyclist
               "junction": 19.3,           # both shuttles just come to a standstill at the line
               "cyclist crossing": 18.6}   # just before the recorded brake onset
SNAPSHOT_TURN = {"junction": -35.0}   # extra map turn (deg)
# map reach behind and ahead of the shuttle (m)
SNAPSHOT_VIEW = {"junction": (22.0, 40.0), "car following": (17.0, 23.0),
                 "pedestrian crossing": (14.0, 16.0), "cyclist crossing": (17.0, 13.0),
                 "cyclist following": (17.0, 23.0)}
# map shifted sideways (m, + left)
SNAPSHOT_SHIFT = {"cyclist crossing": -2.5, "junction": 4.0}
EXAMPLES_FIVE = EXAMPLES + (
    ("validation", "cyclist_following/cyclist_following_042", "cyclist following"),)
# failure cases: bus-stop exit and cyclist crossing
FAILURE_CASES = (
    ("validation", "bus_stop_car_disturbing/busstop_cardisturbing_113", "bus-stop exit"),
    ("validation", "cyclist_crossing/cyclist_crossing_75_028", "cyclist crossing"),
)
FAILURE_HEIGHT_IN = 2.9        # two columns, map and speed only: the panels near square
SLOWDOWN_MARK = dict(marker="|", markersize=9, markeredgewidth=1.6, color="#000000",
                     linestyle="none")   # where the recorded shuttle starts slowing, on the map


EXAMPLE_REC, EXAMPLE_SIM = "#000000", "#e0282e"     # the simulated drive red here


OTHER = "#ffd400"                 # the other road users in the maps: bright yellow ...
SIM_EDGE = "#7a0f1a"              # bordeaux: the edge of the simulated path and shuttle
SIM_WIDTH_MAP = 1.7               # the simulated path's width in the maps (pt)
PATH_EDGE = 0.15                  # outline of the other road users' paths (pt)
OTHER_EDGE = "#0b0b0b"            # ... outlined, so they read on the light road and grass
MAP_ASPHALT = "#a3a4a7"           # the road in the maps: mid gray, white markings on it
MAP_PAVEMENT = "#dededc"          # ... the sidewalks light
MAP_GRASS = "#a9c290"             # ... and the grass a muted green
MAP_CURB, MAP_MARKING = "#4a4a48", "#ffffff"     # ... a thin dark gray curb, white markings
ALONG_DEG = 20.0                  # lane lines drawn only when running within this of the
                                  # shuttle's recorded path nearby (painted objects always)
SHUTTLE_EVERY_M = 15.0            # direction arrows along the shuttle's path: a few
REC_DASH = (0, (1.6, 0.8))          # the recorded (ground truth) lines in the maps: dashed
PLOT_DASH = (0, (3.0, 1.6))         # ... and in the speed and acceleration plots, finer
REC_WIDTH, SIM_WIDTH = 0.8, 1.0     # the recorded and simulated lines in those plots
SLIDER_RATIO = 0.16               # the time ruler's height, against a plot's
RULER, PLAYHEAD = "#1b1b1a", "#4478bc"   # the playhead the color of time marker.pdf
SIMMED_SHADE = "#f3f2ef"          # the plots' background up to the snapshot time
PLAYHEAD_SHAPES = os.path.join(os.path.dirname(__file__), "..", "draw", "playhead_shapes.json")
TICK_W = 0.6                      # every line of the ruler: its axis and both kinds of tick (pt)
MAJOR_TICK, MINOR_TICK = 3.0, 1.5  # tick lengths (pt): the axis' ticks, a tick every second


def playhead_marker(centered: bool = False):
    """The playhead as a marker path with
    its tip at the origin, the body above it: plotted at a point, the tip sits on it.
    `centered`: the shape's middle at the origin instead, for the legend (in line with the text)."""
    import json
    from matplotlib.path import Path as MplPath
    with open(PLAYHEAD_SHAPES) as f:
        shapes = json.load(f)["shapes"]
    verts = np.vstack([np.array(sh["vertices"]) for sh in shapes])
    codes = np.concatenate([sh["codes"] for sh in shapes])
    tip = np.array([(verts[:, 0].min() + verts[:, 0].max()) / 2, verts[:, 1].max()])
    v = (verts - tip) * [1, -1]                     # PDF y runs down: the body above the tip
    if centered:
        v = v - (v.min(axis=0) + v.max(axis=0)) / 2
    return MplPath(v, codes)


# the playhead marker, as in a video editor, and its thin line
PLAYHEAD_MARK = dict(markersize=9, markerfacecolor=PLAYHEAD, markeredgecolor="none",
                     linestyle="none", zorder=13, clip_on=False)
PLAYHEAD_LINE = dict(color=PLAYHEAD, linewidth=0.8)   # as thick as the brake onsets' lines
# emergency-brake onset: simulated orange, recorded dark gray
ONSET_COLOR = {"recorded": "#4a4a48", "simulated": "#ff8c00"}
BRAKE_DOT = dict(marker="o", markersize=4, markeredgecolor="#1b1b1a", markeredgewidth=0.4,
                 linestyle="none", zorder=12)


def star_style(color: str) -> dict:
    """The onset dot of the recorded (EXAMPLE_REC) or simulated (EXAMPLE_SIM) shuttle."""
    who = "simulated" if color == EXAMPLE_SIM else "recorded"
    return dict(BRAKE_DOT, markerfacecolor=ONSET_COLOR[who])
SNAP_BEHIND_M, SNAP_AHEAD_M = 22.0, 18.0     # the map around the shuttle, along its heading


ARROW_EVERY_M = 6.0               # direction arrows along the paths driven, this far apart
ARROW_MIN_MPS = 0.5               # no arrows where it stands or shuffles (a dummy in position)


def path_arrows(ax, t: np.ndarray, x: np.ndarray, y: np.ndarray, moment: float, color: str,
                transform, every: float = ARROW_EVERY_M, size_m: float = 1.0,
                zorder: float = 9, edge: str | None = OTHER_EDGE, edge_width: float = 0.3) -> None:
    """Arrowheads every `every` meters along the path driven before `moment`, where moving."""
    from matplotlib.patches import Polygon
    keep = t <= moment
    if keep.sum() < 2:
        return
    px, py = x[keep], y[keep]
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
    if s[-1] < 1.0:                                # it hardly moved: no direction to show
        return
    speed = np.gradient(s, t[keep])
    for at in np.arange(s[-1] - every / 2, 0.0, -every):     # from the moment backwards
        if np.interp(at, s, speed) < ARROW_MIN_MPS:
            continue
        tail = np.array([np.interp(at - 0.4, s, px), np.interp(at - 0.4, s, py)])
        head = np.array([np.interp(at + 0.4, s, px), np.interp(at + 0.4, s, py)])
        d = (head - tail) / max(np.linalg.norm(head - tail), 1e-9)
        n = np.array([-d[1], d[0]])
        center = (head + tail) / 2
        triangle = [center + d * size_m / 2, center - d * size_m / 2 + n * 0.45 * size_m,
                    center - d * size_m / 2 - n * 0.45 * size_m]
        ax.add_patch(Polygon(triangle, facecolor=color, edgecolor=edge or "none",
                             linewidth=edge_width if edge else 0.0, joinstyle="miter",
                             transform=transform, zorder=zorder))


def shortened(x: np.ndarray, y: np.ndarray, by_m: float) -> tuple[np.ndarray, np.ndarray]:
    """The path with its last `by_m` meters cut off (to end under an arrowhead)."""
    if len(x) < 2:
        return x, y
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    if s[-1] <= by_m:
        return x, y
    end = s[-1] - by_m
    keep = s < end
    return (np.r_[x[keep], np.interp(end, s, x)], np.r_[y[keep], np.interp(end, s, y)])


YELLOW_EVERY_M, YELLOW_EVERY_VRU_M = 12.0, 4.0   # arrows along the other road users' paths


def along_arrows(ax, x: np.ndarray, y: np.ndarray, every_m: float, color: str, transform,
                 size_m: float, zorder: float, edge_width: float) -> None:
    """Arrowheads set into a path: one at its start, then every `every_m` (none in the last
    `every_m`, where its end arrow is), each pointing the way along it, outlined as end_arrow."""
    from matplotlib.patches import Polygon
    pts = np.column_stack([x, y])
    pts = pts[np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 1e-3]]
    if len(pts) < 2:
        return
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    for at in np.arange(size_m, s[-1] - every_m, every_m):
        tip = np.array([np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])])
        back = np.array([np.interp(at - 1.0, s, pts[:, 0]), np.interp(at - 1.0, s, pts[:, 1])])
        d = (tip - back) / max(np.linalg.norm(tip - back), 1e-9)
        n = np.array([-d[1], d[0]])
        triangle = [tip, tip - d * size_m + n * 0.45 * size_m, tip - d * size_m - n * 0.45 * size_m]
        ax.add_patch(Polygon(triangle, facecolor=color, edgecolor=OTHER_EDGE,
                             linewidth=edge_width, joinstyle="miter", transform=transform,
                             zorder=zorder))


def end_arrow(ax, x: np.ndarray, y: np.ndarray, color: str, transform, size_m: float,
              zorder: float, edge_width: float, edge: str = OTHER_EDGE) -> None:
    """One arrowhead at the end of the drawn path, its tip where the path ends, pointing the way
    it went there (over its last meter): the direction without a row of arrows."""
    from matplotlib.patches import Polygon
    pts = np.column_stack([x, y])
    pts = pts[np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 1e-3]]
    if len(pts) < 2:
        return
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if s[-1] < 1.0:                                # it hardly moved: no direction to show
        return
    tip = pts[-1]
    back = np.array([np.interp(s[-1] - 1.0, s, pts[:, 0]), np.interp(s[-1] - 1.0, s, pts[:, 1])])
    d = (tip - back) / max(np.linalg.norm(tip - back), 1e-9)
    n = np.array([-d[1], d[0]])
    triangle = [tip, tip - d * size_m + n * 0.45 * size_m, tip - d * size_m - n * 0.45 * size_m]
    ax.add_patch(Polygon(triangle, facecolor=color, edgecolor=edge, linewidth=edge_width,
                         joinstyle="miter", transform=transform, zorder=zorder))


def _rounded(x0: float, x1: float, y0: float, y1: float, r: float) -> list[tuple]:
    """A closed rectangle with corners rounded at r, in body coordinates."""
    arc = np.linspace(0.0, math.pi / 2, 6)
    out = []
    for cx, cy, start in ((x1 - r, y1 - r, 0.0), (x0 + r, y1 - r, math.pi / 2),
                          (x0 + r, y0 + r, math.pi), (x1 - r, y0 + r, 1.5 * math.pi)):
        out += [(cx + r * math.cos(start + t), cy + r * math.sin(start + t)) for t in arc]
    return out + out[:1]


def car_shape(x: float, y: float, yaw: float, length: float, width: float) -> list[tuple]:
    """A pickup seen from above, to scale: (points, fill or None) in the map frame."""
    L, W = length, width
    parts = [(_rounded(-L / 2, L / 2, -W / 2, W / 2, 0.22 * W), OTHER)]
    for side in (1, -1):                                    # the mirrors, beside the windscreen
        parts.append((_rounded(0.16 * L, 0.24 * L, side * W / 2 - (0.12 * W if side < 0 else 0),
                               side * W / 2 + (0.12 * W if side > 0 else 0), 0.05 * W), OTHER))
    screen = [(0.28 * L, 0.36 * W), (0.18 * L, 0.42 * W), (0.18 * L, -0.42 * W),
              (0.28 * L, -0.36 * W), (0.28 * L, 0.36 * W)]
    parts.append((screen, None))
    parts.append((_rounded(-0.04 * L, 0.18 * L, -0.42 * W, 0.42 * W, 0.08 * W), None))   # roof
    parts.append((_rounded(-0.47 * L, -0.08 * L, -0.40 * W, 0.40 * W, 0.04 * W), None))  # bed
    for v in np.linspace(-0.26, 0.26, 4) * W:               # the bed's ribs
        parts.append(([(-0.43 * L, v), (-0.12 * L, v)], None))
    c, s = math.cos(yaw), math.sin(yaw)
    turn = lambda pts: np.array([(x + c * u - s * v, y + s * u + c * v) for u, v in pts])
    return [(turn(pts), fill) for pts, fill in parts]


PATH_SMOOTH_S = 0.6               # the other road users' drawn paths: Gaussian, this sigma


def smoothed_track(track):
    """The track with its positions smoothed over time (a Gaussian of PATH_SMOOTH_S), for drawing
    only: the recorded GPS of the other vehicle has small kinks a reader would take for steering."""
    import dataclasses
    from scipy.ndimage import gaussian_filter1d
    if len(track.t) < 3:
        return track
    sigma = PATH_SMOOTH_S / max(float(np.median(np.diff(track.t))), 1e-3)
    return dataclasses.replace(track, x=gaussian_filter1d(track.x, sigma, mode="nearest"),
                               y=gaussian_filter1d(track.y, sigma, mode="nearest"))


PERSON_SHAPES = os.path.join(os.path.dirname(__file__), "..", "draw", "person_shapes.json")   # vector, walking up
PERSON_M = 2.4                    # the person drawn this wide: enlarged (life size ~0.5 m), to be seen
BIKER_SHAPES = os.path.join(os.path.dirname(__file__), "..", "draw", "biker_shapes.json")   # vector, riding up
BIKER_M = 5.0                     # the cyclist drawn this long (then ~2.3 m wide, as the person): enlarged, to be seen


@functools.lru_cache(maxsize=1)
def vector_shapes(path: str, size_m: float, axis: int) -> list[tuple]:
    """A drawing's filled shapes (color, Path), in meters: size_m along `axis` (0 its width,
    1 its length), centered on its bounding box, facing +y. From a JSON of PDF paths."""
    import json
    from matplotlib.path import Path as MplPath
    with open(path) as f:
        shapes = json.load(f)["shapes"]
    pts = np.vstack([np.array(sh["vertices"]) for sh in shapes])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale = size_m / (hi[axis] - lo[axis])
    center = (lo + hi) / 2
    out = []
    for sh in shapes:
        v = (np.array(sh["vertices"]) - center) * scale
        v[:, 1] *= -1                               # PDF y runs down
        out.append((tuple(sh["fill"]), MplPath(v, sh["codes"])))
    return out


def person_shapes() -> list[tuple]:
    """The walking person, PERSON_M wide."""
    return vector_shapes(PERSON_SHAPES, PERSON_M, 0)


def biker_shapes() -> list[tuple]:
    """The cyclist on the bicycle seen from above, BIKER_M long."""
    return vector_shapes(BIKER_SHAPES, BIKER_M, 1)


def draw_person(ax, x: float, y: float, yaw: float, to_map, shapes=None) -> None:
    """The walking person (or `shapes`, as biker_shapes()) at (x, y), facing `yaw`, as vector
    shapes on top of the paths."""
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D
    place = Affine2D().rotate(yaw - math.pi / 2).translate(x, y) + to_map
    for color, path in shapes or person_shapes():
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", transform=place,
                               zorder=10))


def brake_onsets(run, r: dict) -> tuple[float | None, float | None]:
    """(recorded, simulated) emergency-brake onset, as the evaluation defines it."""
    rec = r["rec_onset_s"]
    sim = r["sim_onset_s"]
    return rec, sim


SAFETY_AREAS_SHOWN = {"bus-stop exit"}   # the maps that show the simulated shuttle's areas
AREA_ALPHA = 0.32                  # the safety areas' fill: clear, the road still visible under it
ENVELOPE_FILL, OUTER_FILL = "#e0282e", "#eda100"   # the emergency stop's area; the slowdown's
BBOX_EDGE = "#1a1a1a"          # the observed boxes of the other road users, dashed


REC_AREA_FILL, REC_AREA_EDGE = "#6b6b68", "#000000"   # the recorded shuttle's envelope: gray


def draw_safety_areas(ax, run, moment: float, to_map, rec=None, outer: bool = False) -> None:
    """The safety corridor along the arc: the simulated shuttle's at `moment`, and with `rec` the
    same corridor at the recorded shuttle's pose and speed; with `outer` also the outer area."""
    import math
    from matplotlib.patches import Polygon
    from common.scenario import center_ahead_of_reference_m
    vehicle = load_params("vehicle")
    c, o = load_params("safety_corridor"), load_params("outer_area")
    ahead = center_ahead_of_reference_m(vehicle)
    front = ahead + vehicle["length_m"] / 2
    half_w = vehicle["width_m"] / 2

    def area(x0, y0, yaw, kappa, start: float, end: float, half: float) -> np.ndarray:
        """From the front bumper (left +), at the reference point (x0, y0), to the map."""
        c, s_ = math.cos(yaw), math.sin(yaw)
        a = np.linspace(start, end, 40)

        def world(along, beside):
            u = along + front
            if abs(kappa) < 1e-4:
                bx, by = u, beside
            else:
                r = 1.0 / kappa
                sign, big = math.copysign(1.0, r), abs(r)
                d = big - sign * beside
                phi = u / big
                bx, by = d * np.sin(phi), sign * (big - d * np.cos(phi))
            return np.column_stack([x0 + bx * c - by * s_, y0 + bx * s_ + by * c])
        return np.vstack([world(a, np.full_like(a, half)), world(a[::-1], np.full_like(a, -half))])

    def envelope(v: float) -> float:
        return c["reach_m"] + c["headway_s"] * v + v ** 2 / (2 * c["stopping_decel_mps2"])

    state = min(run.result.states, key=lambda q: abs(q.t - moment))
    k = int(np.argmin((run.path.x - state.x) ** 2 + (run.path.y - state.y) ** 2))
    kappa = float(run.path.curvature[k])
    drawn = []
    if outer:
        drawn.append((area(state.x, state.y, state.yaw, kappa, -o["behind_m"],
                           o["reach_m"] + o["headway_s"] * state.speed,
                           half_w + o["beside_m"]), OUTER_FILL, OUTER_FILL, "-", 4.6))
    drawn.append((area(state.x, state.y, state.yaw, kappa, -vehicle["length_m"],
                       envelope(state.speed), half_w + c["beside_m"]),
                  ENVELOPE_FILL, ENVELOPE_FILL, "-", 4.7))
    if rec is not None:                    # the recorded shuttle: its reference point, speed and
        yaw = float(np.interp(moment, rec.t, np.unwrap(rec.yaw)))       # path curvature
        x0 = float(np.interp(moment, rec.t, rec.x)) - ahead * math.cos(yaw)
        y0 = float(np.interp(moment, rec.t, rec.y)) - ahead * math.sin(yaw)
        v = float(np.interp(moment, rec.t, rec.speed))
        t0, t1 = moment - 0.5, moment + 0.5
        dist = float(np.trapezoid(np.interp(np.linspace(t0, t1, 21), rec.t, rec.speed),
                                  np.linspace(t0, t1, 21)))
        turn = float(np.diff(np.interp([t0, t1], rec.t, np.unwrap(rec.yaw)))[0])
        k_rec = turn / dist if dist > 0.05 else 0.0
        drawn.append((area(x0, y0, yaw, k_rec, -vehicle["length_m"], envelope(v),
                           half_w + c["beside_m"]),
                      REC_AREA_FILL, REC_AREA_EDGE, (0, (2.5, 1.2)), 4.65))
    for pts, fill, edge, style, z in drawn:
        ax.add_patch(Polygon(pts, facecolor=fill, alpha=AREA_ALPHA, edgecolor="none",
                             transform=to_map, zorder=z))
        ax.add_patch(Polygon(pts, facecolor="none", edgecolor=edge, linewidth=0.9,
                             linestyle=style, transform=to_map, zorder=z + 0.05))


def snapshot(ax, r: dict, run, at: float | None = None,
             view: tuple[float, float] = (SNAP_BEHIND_M, SNAP_AHEAD_M),
             turn_deg: float = 0.0,
             brakes: tuple[float | None, float | None] = (None, None),
             shift_m: float = 0.0, areas: bool = False,
             slowdown: float | None = None) -> float:
    """The moment the recorded shuttle is closest to another road user, as a map turned so the
    shuttle drives to the right: the recorded (black) and simulated (red) shuttle and the other
    road users (gray) at that moment, and their paths around it. Returns the moment."""
    import math
    from matplotlib.patches import Polygon
    from matplotlib.transforms import Affine2D
    from common.scenario import body_centers
    from evaluation.ttc import boxes as corners
    from common.scenario import center_ahead_of_reference_m
    from figures.draw.vehicle_outline import draw_outline
    from figures.paper.lane_graph import draw_road
    from shuttle_sim.planning.junctions import junction_approaches
    from shuttle_sim.world.agents import ReplayedAgents
    behind, ahead = view
    vehicle = load_params("vehicle")
    scenario, city_map = run.world.scenario, run.world.city_map
    rec = body_centers(scenario.recorded_ego, vehicle["gps_ahead_of_center_m"])
    ahead_c = center_ahead_of_reference_m(vehicle)
    sim = np.array([(s.t, s.x + ahead_c * math.cos(s.yaw), s.y + ahead_c * math.sin(s.yaw),
                     s.yaw, s.speed) for s in run.result.states])
    agents = ReplayedAgents(scenario.agents)
    times = np.arange(rec.t[0], r["_t"][-1], 0.2)
    rx, ry = np.interp(times, rec.t, rec.x), np.interp(times, rec.t, rec.y)
    gaps = [min((math.hypot(a.pose.x - x, a.pose.y - y) for a in agents.at(t)), default=np.inf)
            for t, x, y in zip(times, rx, ry)]
    moment = float(times[int(np.argmin(gaps))]) if at is None else at
    px, py = np.interp(moment, rec.t, rec.x), np.interp(moment, rec.t, rec.y)
    heading = float(np.interp(moment, rec.t, np.unwrap(rec.yaw)))
    # the map turned to the shuttle's heading, and by turn_deg more (a clearer angle on a turn)
    view_heading = heading - math.radians(turn_deg)
    to_map = Affine2D().translate(-px, -py).rotate(-view_heading) + ax.transData
    w_in = ax.get_position().width * ax.figure.get_figwidth()
    h_in = ax.get_position().height * ax.figure.get_figheight()
    half_y = (behind + ahead) * h_in / w_in / 2
    reach = math.hypot(max(behind, ahead), half_y + abs(shift_m))
    # road, lighter asphalt so the paths read
    turn = np.array([[math.cos(-view_heading), -math.sin(-view_heading)],
                     [math.sin(-view_heading), math.cos(-view_heading)]])
    flat = lambda line: (np.asarray(line) - [px, py]) @ turn.T
    draw_road(ax, city_map, flat, reach, asphalt=MAP_ASPHALT, curb_zorder=3, curb=MAP_CURB,
              curb_width=0.6, curb_as_line=True, marking=MAP_MARKING, pavement=MAP_PAVEMENT, whole_road=True,
              pt_per_m=w_in * 72.0 / (behind + ahead), along_deg=ALONG_DEG,
              way=flat(np.column_stack([rec.x, rec.y])), grass=MAP_GRASS)
    # the stop line where the shuttle checks whether to give way, as a white stripe
    front_m = center_ahead_of_reference_m(vehicle) + vehicle["length_m"] / 2
    for approach in junction_approaches(city_map, run.path, load_params("junction_check"),
                                        front_m):
        if approach.stop_line is not None:
            ax.plot(*flat(approach.stop_line).T, color="white", linewidth=1.6,
                    solid_capstyle="butt", zorder=2)
    window = lambda t: (t >= moment - 12) & (t <= moment + 6)
    # the shuttle's own paths over the whole run, from the launch to its end
    from_start = lambda t: np.ones(len(t), dtype=bool)
    for a in agents.at(moment):
        if math.hypot(a.pose.x - px, a.pose.y - py) > reach:
            continue
        tr = next(x for x in scenario.agents if x.agent_id == a.agent_id).track
        tr = smoothed_track(tr)
        keep = window(tr.t)
        # up to where it is furthest from its entry (one direction only)
        idx = np.flatnonzero(keep)
        if len(idx) > 1:
            out = np.hypot(tr.x[idx] - tr.x[idx[0]], tr.y[idx] - tr.y[idx[0]])
            keep[idx[int(np.argmax(out)) + 1:]] = False
        # skip where a followed vehicle drove in the shuttle's lane behind it
        sx, sy = np.interp(moment, sim[:, 0], sim[:, 1]), np.interp(moment, sim[:, 0], sim[:, 2])
        syaw = float(np.interp(moment, sim[:, 0], np.unwrap(sim[:, 3])))
        ahead_of = (tr.x - sx) * math.cos(syaw) + (tr.y - sy) * math.sin(syaw)
        beside = -(tr.x - sx) * math.sin(syaw) + (tr.y - sy) * math.cos(syaw)
        behind_front = (ahead_of < vehicle["length_m"] / 2 + 0.5) & (np.abs(beside) < 1.5)
        idx = np.flatnonzero(keep)
        if len(idx) and behind_front[idx].any() and not behind_front[idx[-1]]:
            keep[idx[:int(np.flatnonzero(behind_front[idx])[-1]) + 1]] = False
        # outline, arrows and line as one shape
        line_x, line_y = shortened(tr.x[keep], tr.y[keep], 1.8 / 2)
        # between the red path (6) and the black dashed one (7)
        ax.plot(line_x, line_y, color=OTHER_EDGE, linewidth=0.9 + 2 * PATH_EDGE,
                solid_capstyle="butt", transform=to_map, zorder=6.4)
        ax.plot(line_x, line_y, color=OTHER, linewidth=0.9, solid_capstyle="butt",
                transform=to_map, zorder=6.6)
        vru = a.kind.lower() in ("pedestrian", "cyclist", "bicycle", "person")
        if a.kind.lower() in ("pedestrian", "person"):
            draw_person(ax, a.pose.x, a.pose.y, a.pose.yaw, to_map)
        elif a.kind.lower() in ("cyclist", "bicycle"):
            draw_person(ax, a.pose.x, a.pose.y, a.pose.yaw, to_map, biker_shapes())
        elif vru or a.length_m < 2.5:
            ax.add_patch(Polygon(corners(a.pose.x, a.pose.y, a.pose.yaw, a.length_m, a.width_m),
                                 facecolor=OTHER, edgecolor=OTHER_EDGE, linewidth=0.5,
                                 transform=to_map, zorder=5))
        else:
            for pts, fill in car_shape(a.pose.x, a.pose.y, a.pose.yaw, a.length_m, a.width_m):
                if fill:
                    # above the shuttles and their paths: the vehicle they react to in front
                    ax.add_patch(Polygon(pts, facecolor=fill, edgecolor=OTHER_EDGE,
                                         linewidth=0.2, transform=to_map, zorder=9.5))
                else:
                    ax.plot(*pts.T, color=OTHER_EDGE, linewidth=0.12, transform=to_map,
                            zorder=9.6)
        end_arrow(ax, tr.x[keep], tr.y[keep], OTHER, to_map, size_m=1.8, zorder=6.5,
                  edge_width=PATH_EDGE)
        along_arrows(ax, tr.x[keep], tr.y[keep], YELLOW_EVERY_VRU_M if vru else YELLOW_EVERY_M,
                     OTHER, to_map, size_m=1.8, zorder=6.5, edge_width=PATH_EDGE)
    sim_pose = (np.interp(moment, sim[:, 0], sim[:, 1]), np.interp(moment, sim[:, 0], sim[:, 2]),
                np.interp(moment, sim[:, 0], np.unwrap(sim[:, 3])))
    # recorded shuttle open, simulated filled
    from matplotlib.path import Path as MplPath
    bodies = [MplPath(corners(px, py, heading, vehicle["length_m"] + 0.3,
                              vehicle["width_m"] + 0.3))]          # the recorded shuttle's

    def open_under(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        under = np.any([b.contains_points(np.column_stack([x, y])) for b in bodies], axis=0)
        return np.where(under, np.nan, x), np.where(under, np.nan, y)

    # the simulated path wide and red underneath, the recorded one dashed and narrow on top
    keep = from_start(sim[:, 0])
    # with a thin bordeaux edge: the edge as a wider line under it, the arrows in between
    ax.plot(sim[keep, 1], sim[keep, 2], color=SIM_EDGE, linewidth=SIM_WIDTH_MAP + 2 * PATH_EDGE,
            transform=to_map, zorder=5.8)
    ax.plot(sim[keep, 1], sim[keep, 2], color=EXAMPLE_SIM, linewidth=SIM_WIDTH_MAP,
            transform=to_map, zorder=6)
    keep = from_start(rec.t) & (rec.t >= sim[0, 0])
    ax.plot(*open_under(rec.x[keep], rec.y[keep]), color=EXAMPLE_REC, linewidth=0.55,
            linestyle=REC_DASH, transform=to_map, zorder=7)
    # shuttle silhouettes: simulated red, recorded black
    for (x, y, yaw), color, fill, lw, z in ((sim_pose, SIM_EDGE, EXAMPLE_SIM, 0.3, 8),
                                             ((px, py, heading), EXAMPLE_REC, None, 0.4, 9)):
        draw_outline(ax, (0.0, 0.0), vehicle["length_m"], vehicle["width_m"], heading="right",
                     lw=lw, zorder=z, color=color, fill=fill, windows_on=False,
                     transform=Affine2D().rotate(yaw).translate(x, y) + to_map)
    if areas:
        draw_safety_areas(ax, run, moment, to_map, rec=rec)
        # road users as the safety check sees them, one perception delay earlier
        seen = moment - load_params("perception")["delay_s"]
        for a in agents.at(seen):
            if math.hypot(a.pose.x - px, a.pose.y - py) <= reach:
                ax.add_patch(Polygon(corners(a.pose.x, a.pose.y, a.pose.yaw, a.length_m,
                                             a.width_m),
                                     facecolor="none", edgecolor=BBOX_EDGE, linewidth=0.5,
                                     linestyle=(0, (2.0, 1.0)), transform=to_map, zorder=10))
    keep = from_start(sim[:, 0])                    # on the simulated (red) path only
    path_arrows(ax, sim[keep, 0], sim[keep, 1], sim[keep, 2], moment, EXAMPLE_SIM, to_map,
                SHUTTLE_EVERY_M, size_m=2.3, zorder=5.9, edge=SIM_EDGE,
                edge_width=PATH_EDGE)                      # merged into the red line
    # where each shuttle was when its emergency brake set in
    for when, track, color in ((brakes[0], (rec.t, rec.x, rec.y), EXAMPLE_REC),
                                (brakes[1], (sim[:, 0], sim[:, 1], sim[:, 2]), EXAMPLE_SIM)):
        if when is not None:
            ax.plot(np.interp(when, track[0], track[1]), np.interp(when, track[0], track[2]),
                    transform=to_map, **star_style(color))
    if slowdown is not None:                        # where the recorded shuttle starts slowing
        ax.plot(np.interp(slowdown, rec.t, rec.x), np.interp(slowdown, rec.t, rec.y),
                transform=to_map, zorder=11, **SLOWDOWN_MARK)
    ax.set_xlim(-behind, ahead)
    ax.set_ylim(shift_m - half_y, shift_m + half_y)
    # one meter the same both ways, whatever size the layout gives the panel: nothing skewed
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():                 # a thin frame around the map
        side.set_linewidth(0.3)
        side.set_color(INK)
    ax.snap_view = (px, py, view_heading, half_y, rec, behind, ahead, shift_m)   # satellite_view
    return moment


def speed_examples(examples: tuple = EXAMPLES,
                   name: str = "speed_examples", height: float | None = None,
                   accel: bool = True, rmse: bool = True, new_legend_only: bool = False
                   ) -> list[str]:
    """Speed and acceleration over time per run, recorded against simulated, under a map
    snapshot; the runs are simulated again for the maps."""
    from evaluation.run import smooth
    from shuttle_sim.config import SimConfig
    from shuttle_sim.simulation import simulate
    extra = 0
    # four columns fill the page width; fewer keep the same column width (the gallery's single runs)
    fig = plt.figure(figsize=(WIDTH * max(len(examples), 4) / 4 if len(examples) >= 4
                              else WIDTH * len(examples) / 4 + 0.35,
                              (height or (2.75 if len(examples) >= 5 else 2.6)) + 0.7 * extra),
                     layout="constrained")
    # a narrow time slider between the map and the plots: where in the run the map is
    rows = 2 if accel else 1           # speed, and acceleration unless left out
    grid = fig.add_gridspec(2 + rows + extra, len(examples),
                            height_ratios=(1.0 if len(examples) >= 5 else 0.95,) * (1 + extra)
                            + (SLIDER_RATIO,) + (1,) * rows)
    maps = [fig.add_subplot(grid[0, c]) for c in range(len(examples))]
    axes = np.empty((rows, len(examples)), dtype=object)
    sliders = []
    for c in range(len(examples)):
        for row in range(rows):
            axes[row, c] = fig.add_subplot(grid[row + 2 + extra, c],
                                           sharex=axes[0, c] if row else None)
            if row < rows - 1:
                axes[row, c].tick_params(labelbottom=False)
        sliders.append(fig.add_subplot(grid[1 + extra, c], sharex=axes[0, c]))
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.02, w_pad=0.01, wspace=0.01)
    lines = ["## Speed examples", ""]
    tops = []                          # one speed scale for every run, to compare them
    braked = set()                     # whose emergency brakes are shown: in the legend
    marks = []                         # per column (snapshot time, brake onsets), drawn last
    overlay = None
    for col, (split, scenario, title) in enumerate(examples):
        r = next(x for x in evaluated(split)
                 if x["scenario"] == scenario)
        run = simulate(scenario, SimConfig(), split=split)
        brakes = brake_onsets(run, r)
        # onsets after the recorded drive are off the time axis
        brakes = tuple(b if b not in (None, "") and float(b) <= float(r["_t"][-1]) else None
                       for b in brakes)
        crossing, slow = False, None
        moment = snapshot(maps[col], r, run, SNAPSHOT_AT.get(title),
                          SNAPSHOT_VIEW.get(title, (SNAP_BEHIND_M, SNAP_AHEAD_M)),
                          SNAPSHOT_TURN.get(title, 0.0), (None, None) if crossing else brakes,
                          SNAPSHOT_SHIFT.get(title, 0.0), areas=title in SAFETY_AREAS_SHOWN,
                          slowdown=slow)
        # which run it is, small in the map's top left corner
        maps[col].text(0.012, 0.975, scenario.split("/")[-1].replace("_", " "),
                       transform=maps[col].transAxes, ha="left", va="top", fontsize=5,
                       color="#0b0b0b", zorder=30,
                       bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="none",
                                 alpha=0.85))
        t, sim = r["_t"], r["_sim"]
        keep = sim[:, 0] <= t[-1]
        v_ax, a_ax = axes[0, col], (axes[1, col] if accel else None)
        for ax in axes[:, col]:          # the waits show in the speed itself: no extra shading
            ax.grid(color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)                   # the grid under the snapshot line
            ax.tick_params(which="both", top=False, right=False, labelsize=6, pad=1.5,
                           length=2)
            ax.yaxis.set_major_locator(MaxNLocator(3))
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        v_ax.plot(t, r["_rec_v"], color=EXAMPLE_REC, linewidth=REC_WIDTH, linestyle=PLOT_DASH,
                  label="recorded", zorder=3)
        v_ax.plot(sim[keep, 0], sim[keep, 3], color=EXAMPLE_SIM, linewidth=SIM_WIDTH,
                  label="simulated")
        if r["_a_rec"] is not None and accel:
            a_ax.plot(*r["_a_rec"], color=EXAMPLE_REC, linewidth=REC_WIDTH, linestyle=PLOT_DASH,
                      zorder=3)
        # applied acceleration, 0 at standstill
        a_sim = smooth(sim[keep, 0], r["_a_sim"][keep])
        a_sim = np.where((sim[keep, 3] < 0.02) & (a_sim < 0), 0.0, a_sim)
        if accel:
            a_ax.plot(sim[keep, 0], a_sim, color=EXAMPLE_SIM, linewidth=SIM_WIDTH)
        marks.append((moment, brakes, (
            ((t, r["_rec_v"]), r["_a_rec"]),
            ((sim[keep, 0], sim[keep, 3]), (sim[keep, 0], a_sim)))))
        braked.update(c for when, c in zip(brakes, (EXAMPLE_REC, EXAMPLE_SIM)) if when is not None)
        top = 1.1 * max(r["_rec_v"].max(), sim[keep, 3].max())
        tops.append(top)
        # the time axis from 0 at the corner to the last sample, no margin either side
        v_ax.set_xlim(0.0, max(float(t[-1]), float(sim[keep, 0][-1])))
        maps[col].set_title(f"({'abcdefgh'[col]}) {title}", loc="left", fontsize=7, pad=2)
        # errors in their plots, where the curves leave room
        for ax, key, unit, y, va in ((v_ax, "speed_rmse_mps", "m/s", 0.95, "top"),
                                     (a_ax, "sim_accel_rmse_mps2", "m/s²", 0.05, "bottom")):
            if rmse and ax is not None and r.get(key) is not None and r[key] == r[key]:
                ax.text(0.03, y, f"RMSE {r[key]:.2f} {unit}", transform=ax.transAxes,
                        ha="left", va=va, fontsize=5.5, color=INK, zorder=11,
                        bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none",
                                  alpha=0.8))
        lines.append(f"- ({'abcdefgh'[col]}) {scenario}: ADE {r['ade_m']:.2f} m, speed RMSE "
                     f"{r['speed_rmse_mps']:.2f} m/s")
    for c, ax in enumerate(axes[0]):
        if c == overlay:            # its own scale and labels
            continue
        ax.set_ylim(0, max(tops))
        if c:                       # one speed scale: its labels on the first column only
            ax.tick_params(labelleft=False)
    # snapshot and onset lines through both plots
    for c, mark in enumerate(marks):
        if mark is None:
            continue
        moment, brakes, curves = mark
        v_ax, a_ax = axes[0, c], (axes[1, c] if accel else None)
        # time ruler: a tick every second, the playhead at the snapshot
        sl = sliders[c]
        t0, t1 = v_ax.get_xlim()
        major = 10.0 if t1 - t0 > 25 else 5.0
        v_ax.xaxis.set_major_locator(MultipleLocator(major))    # shared: the plots' axis too
        step = 2.0 if t1 - t0 > 25 else 1.0
        minor = [x for x in np.arange(np.ceil(t0 / step) * step, t1 + 1e-9, step)
                 if abs(x / major - round(x / major)) > 1e-6]     # within the shown times
        sl.plot(minor, [-1] * len(minor), marker=[(0, 0), (0, 1)], markersize=MINOR_TICK * 2,
                markeredgewidth=TICK_W, color=RULER, linestyle="none", clip_on=False, zorder=2)
        # the plots very lightly shaded up to the snapshot: what has been simulated so far
        for ax in axes[:, c]:
            ax.axvspan(t0, moment, color=SIMMED_SHADE, linewidth=0, zorder=0)
        sl.plot([t0, moment], [-1, -1], color=SIMMED_SHADE, linewidth=2 * MAJOR_TICK,
                solid_capstyle="butt", zorder=0)
        sl.plot(moment, -1, marker=playhead_marker(), **PLAYHEAD_MARK)   # its tip on the line
        # the ruler is the time axis itself (shared with the plots): its spine and ticks
        sl.set_ylim(-1, 1)
        for side in ("top", "left", "right"):
            sl.spines[side].set_visible(False)
        sl.spines["bottom"].set_color(RULER)
        sl.spines["bottom"].set_linewidth(TICK_W)
        sl.tick_params(axis="x", direction="in", length=MAJOR_TICK, width=TICK_W, color=RULER,
                       labelbottom=False, top=False)
        sl.tick_params(axis="y", left=False, right=False, labelleft=False, labelright=False)
        sl.patch.set_visible(False)
        # its line from the playhead's tip, over the ruler, down to the plots
        fig.add_artist(ConnectionPatch((moment, -1), (moment, v_ax.get_ylim()[1]), "data", "data",
                                       axesA=sl, axesB=v_ax, zorder=5, **PLAYHEAD_LINE))
        lines_at = [(moment, PLAYHEAD_LINE)] + [
            (when, dict(color=ONSET_COLOR[who], linewidth=0.8, zorder=1.4))
            for when, who in zip(brakes, ("recorded", "simulated")) if when is not None]
        for when, style in lines_at:
            for ax in axes[:, c]:
                ax.axvline(when, **{"zorder": 1.5, **style})   # behind the curves
            if accel:
                fig.add_artist(ConnectionPatch((when, a_ax.get_ylim()[1]), (when, v_ax.get_ylim()[0]),
                                           "data", "data", axesA=a_ax, axesB=v_ax,
                                           color=style["color"], linewidth=style["linewidth"],
                                           zorder=0))
        # onsets as dots on the ruler, lines down through the plots
        for when, who, color in zip(brakes, ("recorded", "simulated"), (EXAMPLE_REC, EXAMPLE_SIM)):
            if when is None:
                continue
            fig.add_artist(ConnectionPatch((when, -1), (when, v_ax.get_ylim()[1]), "data", "data",
                                           axesA=sl, axesB=v_ax, zorder=0,
                                           color=ONSET_COLOR[who], linewidth=0.8))
            sl.plot(when, -1, clip_on=False, **dict(star_style(color), markersize=3.6))
    # y labels: one line for speed only, two with acceleration
    for row, label in enumerate((("speed\n(m/s)" if accel else "speed (m/s)"),
                                 "acceleration\n(m/s²)")[:rows]):
        axes[row, 0].set_ylabel(label, fontsize=6.5, labelpad=2)
    # the titles in one line down the left, whatever width the tick labels take (a minus sign)
    fig.align_ylabels(axes[:, 0])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor=OTHER, edgecolor=OTHER_EDGE,
                              linewidth=0.5),
                Line2D([], [], marker=playhead_marker(centered=True), markersize=7,
                       markerfacecolor=PLAYHEAD, markeredgecolor="none", linestyle="none")]
    labels += ["other road user", "snapshot time"]
    if braked:
        handles += [Line2D([], [], **star_style(c)) for c in (EXAMPLE_REC, EXAMPLE_SIM)
                    if c in braked]
        labels += [f"{who} emergency brake" for c, who in ((EXAMPLE_REC, "recorded"),
                                                       (EXAMPLE_SIM, "simulated")) if c in braked]
    if any(title in SAFETY_AREAS_SHOWN for _, _, title in examples):
        handles += [plt.Rectangle((0, 0), 1, 1,
                                  facecolor=matplotlib.colors.to_rgba(fill, AREA_ALPHA),
                                  edgecolor=edge, linewidth=0.9, linestyle=style)
                    for fill, edge, style in ((ENVELOPE_FILL, ENVELOPE_FILL, "-"),
                                              (REC_AREA_FILL, REC_AREA_EDGE, (0, (2.5, 1.2))))]
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=BBOX_EDGE,
                                     linewidth=0.5, linestyle=(0, (2.0, 1.0))))
        labels += ["emergency-stop area, simulated", "emergency-stop area, recorded",
                   "observed bounding box"]
    if overlay is not None:
        handles += [Line2D([], [], color=MUTED, linewidth=1.5),
                    Line2D([], [], color=MUTED, linewidth=0.4, alpha=0.5)]
        labels += ["median over runs", "single run"]
        handles.append(Line2D([], [], **SLOWDOWN_MARK))
        labels.append("recorded slowdown")
    fig.supxlabel("time since launch (s)", fontsize=6.5)
    if new_legend_only:                # the rest is the opening figure's: "symbols as in Fig. x"
        shared = {"recorded", "simulated", "other road user", "snapshot time",
                  "recorded emergency brake", "simulated emergency brake"}
        handles, labels = map(list, zip(*[(h, l) for h, l in zip(handles, labels)
                                          if l not in shared]))
        short = {"emergency-stop area, simulated": "stop area (sim.)",
                 "emergency-stop area, recorded": "stop area (rec.)",
                 "observed bounding box": "observed box", "median over runs": "median",
                 "recorded slowdown": "slowdown (rec.)"}
        labels = [short.get(l, l) for l in labels]
    fig.legend(handles, labels, loc="outside upper center", ncol=6 if len(examples) >= 4 else 3,
               frameon=False, fontsize=6.5,
               handlelength=1.8, columnspacing=1.2, borderpad=0.1)
    save(fig, name, pdf_dpi=400)
    return lines


def main() -> None:
    speed_examples(EXAMPLES_FIVE, name="speed_examples")
    speed_examples(FAILURE_CASES, name="failure_cases", height=FAILURE_HEIGHT_IN, accel=False,
                   rmse=False)


if __name__ == "__main__":
    main()
