"""Junctions on the path where the shuttle may give way: stop line and conflicting lanes,
from the map."""

import math

import numpy as np
from matplotlib.path import Path as Outline
from scipy.spatial import cKDTree

from common.map_format import CityMap, Lane
from shuttle_sim.messages import ConflictLane, JunctionApproach, Path

CROSS_M = 3.5               # a lane this close to the path meets it (about a lane width)
PARALLEL_DEG = 20.0         # a lane meeting the path at less than this runs alongside it
SAME_WAY_DEG = 45.0         # a lane starting beside the path this close to its heading goes its way
LANE_HALF_M = 1.75          # half a lane's width where its borders do not give it
STEP_M = 0.25               # lanes resampled this fine
GATE_SEARCH_M = 10.0        # a gate counts when it crosses the path this close to the entry


def angle(a: float, b: float) -> float:
    """Between two headings [deg], 0-180."""
    return abs(math.degrees((a - b + math.pi) % (2 * math.pi) - math.pi))


def length(xy: np.ndarray) -> float:
    return float(np.hypot(*np.diff(xy, axis=0).T).sum())


def resample(xy: np.ndarray, step: float = STEP_M) -> np.ndarray:
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    s = np.arange(0.0, d[-1] + 1e-9, step) if d[-1] > 0 else np.array([0.0])
    return np.column_stack([np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])])


def both_ways(lane: Lane) -> list[np.ndarray]:
    """A driving lane's centerline either way; none for other lanes."""
    if lane.lane_type != "Driving" or len(lane.centerline) < 2:
        return []
    return [lane.centerline, lane.centerline[::-1]]


def half_width(lane: Lane) -> float:
    if len(lane.left) < 2 or len(lane.right) < 2:
        return LANE_HALF_M
    return float(np.median(cKDTree(lane.right).query(lane.left)[0])) / 2


def crossing_s(path: Path, line: np.ndarray) -> float | None:
    """Distance along the path where the segment `line` crosses it, if it does."""
    p0, p1 = line[0], line[-1]
    a = np.column_stack([path.x[:-1], path.y[:-1]])
    b = np.column_stack([path.x[1:], path.y[1:]])
    r, q = b - a, p1 - p0
    den = r[:, 0] * q[1] - r[:, 1] * q[0]
    ok = np.abs(den) > 1e-12
    w = p0 - a
    t = np.where(ok, (w[:, 0] * q[1] - w[:, 1] * q[0]) / np.where(ok, den, 1), -1)
    u = np.where(ok, (w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0]) / np.where(ok, den, 1), -1)
    hit = np.flatnonzero(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))
    if not len(hit):
        return None
    k = hit[0]
    return float(path.s[k] + t[k] * (path.s[k + 1] - path.s[k]))


def back_through_neighbors(city_map: CityMap, lane: Lane, line: np.ndarray,
                            need_m: float) -> np.ndarray:
    """`line` with the lanes that end where it starts prepended until it reaches `need_m` back."""
    seen = {lane.lane_id}
    while length(line) < need_m:
        found = None
        for c in lane.predecessors + lane.successors:
            prev = city_map.lanes.get(c.lane_id)
            if prev is None or prev.lane_id in seen:
                continue
            for prev_line in both_ways(prev):
                if np.hypot(*(prev_line[-1] - line[0])) < 1.0:
                    found = prev, prev_line
                    break
            if found:
                break
        if found is None:
            break
        lane, prev_line = found
        seen.add(lane.lane_id)
        line = np.vstack([prev_line, line[1:]])
    return line


def junction_approaches(city_map: CityMap, path: Path, params: dict,
                        front_m: float) -> tuple[JunctionApproach, ...]:
    pts = np.column_stack([path.x, path.y])
    tree = cKDTree(pts)
    out = []
    for junction in city_map.junctions.values():
        inside = np.zeros(len(pts), bool)
        for ring in junction.outlines:
            inside |= Outline(ring).contains_points(pts)
        if not inside.any():
            continue
        entry_s = float(path.s[np.argmax(inside)])
        crossings = [(s, g.line) for g in city_map.gates.values() if g.lane_id in junction.lane_ids
                     for s in [crossing_s(path, g.line)]
                     if s is not None and abs(s - entry_s) <= GATE_SEARCH_M]
        stop_s, stripe = (min(crossings, key=lambda c: abs(c[0] - entry_s)) if crossings
                          else (entry_s, None))
        if stop_s <= front_m:
            continue
        lanes = []
        for lane_id in junction.lane_ids:
            lane = city_map.lanes.get(lane_id)
            for line in [] if lane is None else both_ways(lane):
                found = conflict_lane(city_map, lane, line, path, pts, tree, params)
                if found is not None:
                    lanes.append(found)
        if lanes:
            out.append(JunctionApproach(stop_line_s_m=stop_s, lanes=tuple(lanes), stop_line=stripe))
    return tuple(sorted(out, key=lambda a: a.stop_line_s_m))


def conflict_lane(city_map: CityMap, lane: Lane, line: np.ndarray, path: Path, pts: np.ndarray,
                  tree: cKDTree, params: dict) -> ConflictLane | None:
    """The lane, driven along `line`, as a conflict lane; None when it does not cross or merge
    with the path."""
    dense = resample(line)
    if len(dense) < 2:
        return None
    heading = np.arctan2(*np.diff(dense, axis=0).T[::-1])
    heading = np.r_[heading, heading[-1]]
    d, i = tree.query(dense)
    if not (d < CROSS_M).any():
        return None                             # never meets the path
    if d[0] < CROSS_M and angle(heading[0], path.yaw[i[0]]) < SAME_WAY_DEG:
        return None                             # starts beside the path, going its way
    near_lane, _ = cKDTree(dense).query(pts)
    k = int(np.argmax(near_lane < CROSS_M))     # the path's first point near the lane
    at = int(np.argmin(np.hypot(*(dense - pts[k]).T)))
    across = angle(heading[at], path.yaw[k])
    if min(across, 180.0 - across) < PARALLEL_DEG:
        return None                             # alongside the path, not across it
    after = length(dense[at:])                  # from the conflict point to the lane's end
    full = resample(back_through_neighbors(city_map, lane, line, after + params["up_m"] + 5.0))
    return ConflictLane(centerline=full, s_conflict_m=length(full) - after,
                        half_width_m=half_width(lane))
