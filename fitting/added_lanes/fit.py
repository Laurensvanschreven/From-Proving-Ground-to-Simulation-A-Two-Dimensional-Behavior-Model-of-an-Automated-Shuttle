"""Fit the added lanes (junction turn, lane change) to the recorded runs that drive them."""

import numpy as np
import yaml
from scipy.optimize import minimize

from common.geometry import cut, length, project, resample, without_repeats
from common.paths import MAP_PATH
from preprocessing.map.added_lanes import (ADDED_LANES_PATH, add_lanes, corner, forward,
                                           lane_change_centerline, load_added, polyline,
                                           turn_centerline)
from preprocessing.map.read import read_map
from shuttle_sim.config import PathConfig
from shuttle_sim.planning.path.path_builder import _shifted
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.world.scenario import load_scenario, split_of, usable

NEAR_M = 6.0
ON_LANE_M = 1.5
AROUND_M = 25.0
KEPT_LENGTH = {"lane_change_south_back"}     # its length kept, its start fitted


def shifts(name: str) -> tuple[float, tuple[float, float], float]:
    """The lane offsets around the added lane `name` as the planner uses them: at the end of
    the lane before it, along it (start, end), at the start of the lane after it."""
    city_map = add_lanes(read_map(MAP_PATH), load_added())   # not the cache: stale after a fit
    graph = build_lane_graph(city_map)
    lane = city_map.lanes[f"added:{name}"]

    def offset(ids, end):
        values = [graph.offsets[i][end] for i in ids if i in graph.offsets]
        return float(np.mean(values)) if values else 0.0

    return (offset([k.lane_id for k in lane.predecessors], 1),
            graph.offsets.get(f"added:{name}", (0.0, 0.0)),
            offset([k.lane_id for k in lane.successors], 0))


def as_planned(parts: list[tuple[np.ndarray, tuple[float, float]]]) -> np.ndarray:
    """The line through `parts` (polyline, offset at its start and end) shifted sideways as the
    path builder shifts a route."""
    spacing = PathConfig().spacing_m
    lines, offsets = [], []
    for line, (a, b) in parts:
        line = without_repeats(line)
        if len(line) < 2:
            continue
        line = resample(line, spacing)
        lines.append(line)
        offsets.append(np.linspace(a, b, len(line)))
    return _shifted(np.vstack(lines), np.concatenate(offsets), spacing)


def drives(split: str) -> dict[str, np.ndarray]:
    """{run: recorded positions (vehicle center) from launch to the first stop}, from the cache."""
    return {name: np.column_stack([sc.recorded_ego.x, sc.recorded_ego.y])
            for name in usable(split) for sc in [load_scenario(name, split_of(name))]}


def fit_turn(approach: np.ndarray, departure: np.ndarray, runs: dict[str, np.ndarray],
             shift: tuple) -> dict:
    vertex, _, _ = corner(approach, departure)
    before = vertex + 10 * (approach[-1] - vertex) / np.linalg.norm(approach[-1] - vertex)
    after = vertex + 10 * (departure[0] - vertex) / np.linalg.norm(departure[0] - vertex)

    def near(xy, point, distance):
        return np.linalg.norm(xy - point, axis=1).min() < distance

    used = sorted(name for name, xy in runs.items()
                  if near(xy, vertex, NEAR_M) and near(xy, before, ON_LANE_M)
                  and near(xy, after, ON_LANE_M))
    points = np.vstack([runs[name] for name in used])
    points = points[np.linalg.norm(points - vertex, axis=1) < AROUND_M]

    def lane_through(legs):
        turn, split = turn_centerline(approach, departure, *legs)
        before, own, after = shift
        return as_planned([(cut(approach, 0.0, split if split is not None else length(approach)),
                            (before, before)), (turn, own), (departure, (after, after))])

    def loss(legs):
        if min(legs) <= 1.0:
            return np.inf
        try:
            lane = lane_through(legs)
        except ValueError:
            return np.inf
        return float(np.mean([project(lane, p)[0] for p in points]))

    best = minimize(loss, x0=[15.0, 10.0], method="Nelder-Mead", options=dict(xatol=0.01))
    return dict(entry_m=round(float(best.x[0]), 2), exit_m=round(float(best.x[1]), 2),
                residual_m=round(float(best.fun), 3), runs=used, points=len(points))


def fit_lane_change(lanes: dict, from_lane: str, to_lane: str, start_m: float,
                    length_m: float, runs: dict[str, np.ndarray], shift: tuple,
                    keep_length: bool = False) -> dict:
    change, from_ids, to_ids = lane_change_centerline(lanes, from_lane, to_lane, start_m,
                                                      length_m)
    from_line, to_line = polyline(lanes, from_ids), polyline(lanes, to_ids)
    leaves = project(from_line, change[0])[1]
    # up to the middle of the change: runs may start from rest within it
    middle = change[len(change) // 2]
    before = cut(from_line, max(leaves - AROUND_M, 0.0), project(from_line, middle)[1])
    joined = project(to_line, change[-1])[1]
    after = cut(to_line, joined, min(joined + AROUND_M, length(to_line)))

    def passes(xy):
        """On the lane it leaves before the change, and then on the lane it joins, clear of
        the one it left."""
        on_before = [k for k, p in enumerate(xy) if project(before, p)[0] < ON_LANE_M]
        on_after = [k for k, p in enumerate(xy) if project(after, p)[0] < ON_LANE_M
                    and project(from_line, p)[0] > ON_LANE_M]
        return bool(on_before and on_after and on_before[0] < on_after[-1])

    used = sorted(name for name, xy in runs.items() if passes(xy))
    points = np.vstack([runs[name] for name in used])
    points = points[np.linalg.norm(points - middle, axis=1) < length_m / 2 + AROUND_M]

    def loss(values):
        if values[1] <= 5.0:
            return np.inf
        try:
            lane, *_ = lane_change_centerline(lanes, from_lane, to_lane, *values)
        except ValueError:
            return np.inf
        before, own, after = shift
        through = as_planned([(cut(from_line, 0.0, project(from_line, lane[0])[1]),
                               (before, before)), (lane, own),
                              (cut(to_line, project(to_line, lane[-1])[1], length(to_line)),
                               (after, after))])
        return float(np.mean([project(through, p)[0] for p in points]))

    if keep_length:
        best = minimize(lambda v: loss([v[0], length_m]), x0=[start_m], method="Nelder-Mead",
                        options=dict(xatol=0.05))
        values, residual = [float(best.x[0]), length_m], best.fun
    else:
        best = minimize(loss, x0=[start_m, length_m], method="Nelder-Mead",
                        options=dict(xatol=0.05))
        values, residual = [float(v) for v in best.x], best.fun
    return dict(start_m=round(values[0], 2), length_m=round(values[1], 2),
                residual_m=round(float(residual), 3), runs=used, points=len(points))


def fit() -> dict:
    city_map = read_map(MAP_PATH)
    added = load_added()
    runs = drives("calibration")
    for name, spec in added.items():
        if spec["kind"] == "turn":
            approach = forward(city_map.lanes[spec["from_lane"]]).centerline
            departure = forward(city_map.lanes[spec["to_lane"]]).centerline
            result = fit_turn(approach, departure, runs, shifts(name))
            spec["entry_m"], spec["exit_m"] = result["entry_m"], result["exit_m"]
            values = f"entry {result['entry_m']} m, exit {result['exit_m']} m"
        else:
            result = fit_lane_change(dict(city_map.lanes), spec["from_lane"], spec["to_lane"],
                                     spec["start_m"], spec["length_m"], runs,
                                     shifts(name), keep_length=name in KEPT_LENGTH)
            spec["start_m"], spec["length_m"] = result["start_m"], result["length_m"]
            values = f"start {result['start_m']} m, length {result['length_m']} m"
        spec["source"] = (f"fitted on {len(result['runs'])} calibration runs, mean distance "
                          f"{result['residual_m']} m")
        print(f"{name}: {values}, mean distance {result['residual_m']} m on "
              f"{len(result['runs'])} runs")
    with open(ADDED_LANES_PATH) as f:
        header = "".join(line for line in f if line.startswith("#"))
    with open(ADDED_LANES_PATH, "w") as f:
        f.write(header)
        yaml.safe_dump(added, f, sort_keys=False, width=100)
    return added
