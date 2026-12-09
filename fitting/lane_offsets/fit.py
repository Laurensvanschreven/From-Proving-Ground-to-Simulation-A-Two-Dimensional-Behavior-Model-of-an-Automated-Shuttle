"""Lane offsets from the data: per map lane, the median sideways offset (+ left) of the recorded
drives from its centerline, on straights, for lanes with at least MIN_LANE_POINTS points."""
import math
from collections import defaultdict

import numpy as np
from matplotlib.path import Path as Polygon

from common.geometry import chord_curvature, chord_headings, points_at, project, resample
from common.params import load_params
from common.recorded import to_goal
from shuttle_sim.world.map import load_map
from shuttle_sim.world.scenario import load_scenario, split_of, usable

STEP_M = 0.5
CHORD_HALF_M = 2.0
STRAIGHT_CURVATURE = 0.005
SAME_WAY = 0.9              # cos of the angle between drive and lane
MIN_LANE_POINTS = 40


def straight_lanes(city_map) -> list[tuple]:
    """(id, outline, bounding box, centerline in travel direction) of the map's driving lanes
    outside junctions (added lanes are fitted to the drives already)."""
    junction = {k for j in city_map.junctions.values() for k in j.lane_ids}
    out = []
    for lane in city_map.lanes_of_type("Driving"):
        if (lane.lane_id in junction or len(lane.left) < 2 or len(lane.right) < 2
                or len(lane.centerline) < 2):
            continue
        ring = np.vstack([lane.left, lane.right[::-1]])
        c = lane.centerline if lane.travel_direction == "Forward" else lane.centerline[::-1]
        out.append((lane.lane_id, Polygon(ring), (*ring.min(axis=0), *ring.max(axis=0)), c))
    return out


def offsets(drive: np.ndarray, lanes: list[tuple]) -> list[tuple[float, str]]:
    """(offset, lane id) of every straight point of a drive inside a lane pointing its way."""
    out = []
    rec = resample(drive, STEP_M)
    for p, h, k in zip(rec, chord_headings(rec, CHORD_HALF_M), chord_curvature(rec, CHORD_HALF_M)):
        if abs(k) > STRAIGHT_CURVATURE:
            continue
        best = None
        for lane_id, poly, (x0, y0, x1, y1), c in lanes:
            if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1) or not poly.contains_point(p):
                continue
            _, s, hc = project(c, p)
            if math.cos(hc - h) < SAME_WAY:
                continue
            foot = points_at(c, s)
            off = math.cos(hc) * (p[1] - foot[1]) - math.sin(hc) * (p[0] - foot[0])
            if best is None or abs(off) < abs(best[0]):
                best = (off, lane_id)
        if best:
            out.append(best)
    return out


def fit(split: str = "calibration") -> dict[str, tuple[float, float, int]]:
    """Per lane: (median offset, spread of the run means, number of runs)."""
    behind = load_params("vehicle")["no_slip_behind_gps_m"]
    lanes = straight_lanes(load_map())
    by_lane = defaultdict(list)
    for name in usable(split):
        drive, _ = to_goal(load_scenario(name, split_of(name)), behind)
        for off, lane_id in offsets(drive, lanes):
            by_lane[lane_id].append((off, name))
    out = {}
    for lane_id, points in by_lane.items():
        if len(points) < MIN_LANE_POINTS:
            continue
        values = np.array([o for o, _ in points])
        run_means = [np.mean([o for o, s in points if s == r]) for r in {s for _, s in points}]
        out[lane_id] = (float(np.median(values)), float(np.std(run_means)), len(run_means))
    return out
