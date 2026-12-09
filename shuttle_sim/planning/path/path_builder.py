"""Path from a route: the lane centerlines (shifted by the lane offsets), eased onto the
start and goal poses with quintic offsets, then made drivable by the smoother."""
import math
import warnings
from dataclasses import dataclass

import numpy as np

from common.scenario import Pose
from shuttle_sim.config import PathConfig, SmoothingConfig
from common.geometry import arclength, headings, resample
from shuttle_sim.messages import Path
from shuttle_sim.planning.route.lane_graph import LaneGraph
from shuttle_sim.planning.path.smoother import make_drivable
from shuttle_sim.planning.route.search import Route

_EASE_STEP_M = 0.25            # resolution of the ease length search
OFFSET_RAMP_M = 20.0           # a step in the lane offset is spread over twice this
_CURVATURE_SAMPLES = 201


@dataclass(frozen=True)
class Ease:
    offset_m: float           # the pose's sideways offset from the lane (left positive)
    heading_rad: float        # the pose's heading relative to the lane
    length_m: float
    shortened: bool           # shorter than the curvature limit asks for


def quintic(offset: float, slope: float) -> np.ndarray:
    """Coefficients c0..c5 of y(tau) with y(0) = offset, y'(0) = slope, y''(0) = 0 and y, y',
    y'' zero at tau = 1. `slope` is dy/dtau, i.e. the tangent of the heading times the length."""
    c3, c4, c5 = np.linalg.solve([[1, 1, 1], [3, 4, 5], [6, 12, 20]],
                                 [-offset - slope, -slope, 0.0])
    return np.array([offset, slope, 0.0, c3, c4, c5])


def peak_curvature(offset: float, heading: float, length: float) -> float:
    """Largest curvature the ease adds over a straight lane."""
    c = quintic(offset, math.tan(heading) * length)
    tau = np.linspace(0.0, 1.0, _CURVATURE_SAMPLES)
    poly = np.polynomial.polynomial
    dy = poly.polyval(tau, poly.polyder(c)) / length
    ddy = poly.polyval(tau, poly.polyder(c, 2)) / length ** 2
    return float(np.max(np.abs(ddy / (1 + dy ** 2) ** 1.5)))


def ease_length(offset: float, heading: float, room_m: float, cfg: PathConfig) -> Ease:
    """The shortest ease within the curvature limit, no longer than `room_m`."""
    if abs(offset) < 1e-3 and abs(heading) < 1e-3:
        return Ease(offset, heading, 0.0, False)
    length = cfg.ease_min_m
    while length < room_m and peak_curvature(offset, heading, length) > cfg.ease_max_curvature:
        length += _EASE_STEP_M
    length = min(length, room_m)
    return Ease(offset, heading, length,
                peak_curvature(offset, heading, length) > cfg.ease_max_curvature)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _straight_room(heading: np.ndarray, spacing: float, straight_deg: float) -> float:
    """Distance from the first point along which the heading stays within `straight_deg`."""
    turned = np.abs(heading - heading[0]) > math.radians(straight_deg)
    return (int(np.argmax(turned)) if turned.any() else len(heading) - 1) * spacing


def _pose_offset(pose: Pose, point: np.ndarray, heading: float) -> tuple[float, float]:
    normal = np.array([-math.sin(heading), math.cos(heading)])
    return float((np.array([pose.x, pose.y]) - point) @ normal), _wrap(pose.yaw - heading)


def plan_eases(centerline: np.ndarray, start: Pose, goal: Pose,
               cfg: PathConfig) -> tuple[Ease, Ease]:
    """The start and goal eases for an evenly spaced centerline from the start's projection to
    the goal's."""
    lane_heading = headings(centerline)
    total = (len(centerline) - 1) * cfg.spacing_m
    d_start, h_start = _pose_offset(start, centerline[0], lane_heading[0])
    d_goal, h_goal = _pose_offset(goal, centerline[-1], lane_heading[-1])
    room_start = _straight_room(lane_heading, cfg.spacing_m, cfg.ease_straight_deg)
    room_goal = _straight_room(lane_heading[::-1], cfg.spacing_m, cfg.ease_straight_deg)
    ease_start = ease_length(d_start, h_start, room_start, cfg)
    ease_goal = ease_length(d_goal, -h_goal, room_goal, cfg)   # the goal ease runs backwards
    if ease_start.length_m + ease_goal.length_m > total:
        share = total / (ease_start.length_m + ease_goal.length_m)
        ease_start = Ease(d_start, h_start, ease_start.length_m * share, True)
        ease_goal = Ease(d_goal, -h_goal, ease_goal.length_m * share, True)
    return ease_start, ease_goal


def _fade(ease: Ease, s: np.ndarray) -> np.ndarray:
    """Minimum-jerk fade from 1 at the pose to 0 at the ease's end."""
    if ease.length_m <= 0.0:
        return np.zeros_like(s)
    tau = np.clip(s / ease.length_m, 0.0, 1.0)
    return 1 - 10 * tau ** 3 + 15 * tau ** 4 - 6 * tau ** 5


def _leftover(pose: Pose, point: np.ndarray, heading: float) -> np.ndarray:
    """What remains of the gap from the lane point to the pose after the sideways offset: zero
    for a perpendicular projection, small where the nearest lane point is a corner."""
    normal = np.array([-math.sin(heading), math.cos(heading)])
    gap = np.array([pose.x, pose.y]) - point
    return gap - (gap @ normal) * normal


def _offsets(ease: Ease, s: np.ndarray) -> np.ndarray:
    """The ease's sideways offset at distances `s` from its pose (zero beyond it)."""
    if ease.length_m <= 0.0:
        return np.zeros_like(s)
    c = quintic(ease.offset_m, math.tan(ease.heading_rad) * ease.length_m)
    tau = np.clip(s / ease.length_m, 0.0, 1.0)
    return np.polynomial.polynomial.polyval(tau, c)


def _route_offsets(graph: LaneGraph, route: Route, n: int, spacing: float) -> np.ndarray:
    """The lane offset at each of the `n` evenly spaced points of the route's centerline."""
    at, values, done = [], [], 0.0
    for node_id, s_from, s_to in route.pieces:
        node = graph.nodes[node_id]
        starts = np.r_[node.lane_starts_m, node.length_m]
        for s in np.arange(s_from, s_to, spacing / 2):
            k = int(np.clip(np.searchsorted(starts, s, side="right") - 1, 0, len(node.lane_ids) - 1))
            a, b = graph.offsets.get(node.lane_ids[k], (0.0, 0.0))
            share = (s - starts[k]) / max(starts[k + 1] - starts[k], 1e-9)
            at.append(done + s - s_from)
            values.append(a + (b - a) * min(max(share, 0.0), 1.0))
        done += s_to - s_from
    if not at:
        return np.zeros(n)
    return np.interp(np.arange(n) * spacing, at, values)


def _shifted(centerline: np.ndarray, offset: np.ndarray, spacing: float) -> np.ndarray:
    """The centerline moved sideways by `offset` (left +), smoothed along it first."""
    w = max(int(round(OFFSET_RAMP_M / spacing)), 1)
    for _ in range(2):
        padded = np.r_[np.full(w, offset[0]), offset, np.full(w, offset[-1])]
        offset = np.convolve(padded, np.ones(2 * w + 1) / (2 * w + 1), "same")[w:-w]
    heading = headings(centerline)
    return centerline + offset[:, None] * np.column_stack([-np.sin(heading), np.cos(heading)])


def eased_path(graph: LaneGraph, route: Route, start: Pose, goal: Pose,
               cfg: PathConfig) -> np.ndarray:
    """The route's centerline with the eases from the start pose and into the goal pose, evenly
    spaced; not yet made drivable."""
    centerline = resample(route.xy(graph), cfg.spacing_m)
    if graph.offsets:
        centerline = _shifted(centerline, _route_offsets(graph, route, len(centerline),
                                                         cfg.spacing_m), cfg.spacing_m)
    ease_start, ease_goal = plan_eases(centerline, start, goal, cfg)
    for name, ease in (("start", ease_start), ("goal", ease_goal)):
        if ease.shortened:
            warnings.warn(f"{name} ease shortened to {ease.length_m:.1f} m: its curvature "
                          f"exceeds {cfg.ease_max_curvature} 1/m")
    lane_heading = headings(centerline)
    s = np.arange(len(centerline)) * cfg.spacing_m
    offset = _offsets(ease_start, s) + _offsets(ease_goal, s[-1] - s)
    normals = np.column_stack([-np.sin(lane_heading), np.cos(lane_heading)])
    leftover = (_fade(ease_start, s)[:, None] * _leftover(start, centerline[0], lane_heading[0])
                + _fade(ease_goal, s[-1] - s)[:, None]
                * _leftover(goal, centerline[-1], lane_heading[-1]))
    return resample(centerline + offset[:, None] * normals + leftover, cfg.spacing_m)


def target_radius_m(vehicle_params: dict, smoothing: SmoothingConfig) -> float:
    """The smallest radius the path may have: the shuttle's smallest turning radius at
    `curvature_fraction` of its largest curvature."""
    steer = math.radians(vehicle_params["max_steer_deg"])
    smallest = vehicle_params["wheelbase_m"] / math.tan(steer)
    return smallest / smoothing.curvature_fraction


def build_path(graph: LaneGraph, route: Route, start: Pose, goal: Pose, cfg: PathConfig,
               smoothing: SmoothingConfig, vehicle_params: dict, path_params: dict) -> Path:
    """The path the controller tracks: eased onto and off the lane, made drivable
    (planning/path/smoother.py), in waypoints every `spacing_m`."""
    drivable = make_drivable(eased_path(graph, route, start, goal, cfg),
                             target_radius_m(vehicle_params, smoothing),
                             path_params["entry_fraction"], smoothing.final_shift_m,
                             cfg.spacing_m)
    for stretch in drivable.left:
        warnings.warn(f"{stretch.kind} at {stretch.s_from:.0f}-{stretch.s_to:.0f} m still "
                      f"tighter than {target_radius_m(vehicle_params, smoothing):.2f} m")
    xy = drivable.xy
    return Path(x=xy[:, 0], y=xy[:, 1], yaw=drivable.yaw, s=arclength(xy),
                curvature=drivable.curvature)
