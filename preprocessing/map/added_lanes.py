"""Lanes the map lacks but the shuttle drives (a junction turn, a lane change), added to the
processed map from added_lanes.yaml."""
import math
import os

import numpy as np
import yaml

from common.geometry import (chord_headings, cut, length, points_at, project, without_repeats)
from common.map_format import CityMap, Connection, Junction, Lane

ADDED_LANES_PATH = os.path.join(os.path.dirname(__file__), "added_lanes.yaml")
DIRECTION_M = 5.0     # a lane's direction at its end, over this chord
SPACING_M = 0.25
AROUND_M = 20.0       # the lanes followed beyond a lane change, for the blend


def load_added(path: str = ADDED_LANES_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def forward(lane: Lane) -> Lane:
    """The lane with its geometry and links in its direction of travel."""
    if lane.travel_direction != "Backward":
        return lane
    return Lane(lane.lane_id, lane.lane_type, lane.centerline[::-1].copy(),
                lane.right[::-1].copy(), lane.left[::-1].copy(), lane.predecessors,
                lane.successors, "Forward")


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _direction(xy: np.ndarray, at_end: bool) -> np.ndarray | None:
    if len(xy) < 2 or length(xy) < 1e-6:
        return None
    total = length(xy)
    if at_end:
        return _unit(xy[-1] - points_at(xy, max(total - DIRECTION_M, 0.0)))
    return _unit(points_at(xy, min(DIRECTION_M, total)) - xy[0])


def chain(lanes: dict[str, Lane], lane_id: str, distance_m: float, ahead: bool) -> list[str]:
    """Lanes from `lane_id` on (or back) until `distance_m` is covered, taking at every branch
    the one that goes most straight on. In order of travel; `lane_id` included."""
    ids, covered = [lane_id], 0.0
    while covered < distance_m:
        lane = forward(lanes[ids[-1] if ahead else ids[0]])
        links = [c.lane_id for c in (lane.successors if ahead else lane.predecessors)
                 if c.lane_id in lanes]
        if not links:
            break
        heading = _direction(lane.centerline, at_end=ahead)

        def turn(k):
            d = _direction(forward(lanes[k]).centerline, at_end=not ahead)
            return 0.0 if heading is None or d is None else -float(np.dot(heading, d))
        best = min(links, key=turn)
        if best in ids:
            break
        ids = ids + [best] if ahead else [best] + ids
        covered += length(forward(lanes[best]).centerline)
    return ids


def polyline(lanes: dict[str, Lane], ids: list[str]) -> np.ndarray:
    return without_repeats(np.vstack([forward(lanes[k]).centerline for k in ids
                                      if len(lanes[k].centerline)]))


def _containing(lanes: dict[str, Lane], ids: list[str], point: np.ndarray) -> str:
    return min((k for k in ids if len(lanes[k].centerline) >= 2),
               key=lambda k: project(forward(lanes[k]).centerline, point)[0])


def corner(approach: np.ndarray, departure: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(vertex, distance from the approach's end to it, from it to the departure's start), for
    centerlines in their direction of travel."""
    d_in = _direction(approach, at_end=True)
    d_out = _direction(departure, at_end=False)
    t_in, t_out = np.linalg.solve(np.column_stack([d_in, -d_out]), departure[0] - approach[-1])
    return approach[-1] + t_in * d_in, float(t_in), float(-t_out)


def turn_centerline(approach: np.ndarray, departure: np.ndarray, entry_m: float,
                    exit_m: float) -> tuple[np.ndarray, float | None]:
    """The added turn's centerline, and where along the approach it starts (None: at its end)."""
    vertex, room_in, room_out = corner(approach, departure)
    if exit_m > room_out:
        raise ValueError(f"exit leg {exit_m:.1f} m runs past the departure lane's start "
                         f"({room_out:.1f} m)")
    split = None
    if entry_m > room_in:
        split = length(approach) - (entry_m - room_in)
        start = points_at(approach, split)
    else:
        start = vertex + entry_m * _unit(approach[-1] - vertex)
    end = vertex + exit_m * _unit(departure[0] - vertex)
    tt = np.linspace(0.0, 1.0, max(3, math.ceil((entry_m + exit_m) / SPACING_M)))[:, None]
    curve = (1 - tt) ** 2 * start + 2 * (1 - tt) * tt * vertex + tt ** 2 * end
    straight = np.linspace(end, departure[0], max(2, math.ceil(room_out - exit_m) + 1))[1:]
    return np.vstack([curve, straight]), split


def lane_change_centerline(lanes: dict[str, Lane], from_lane: str, to_lane: str,
                           start_m: float, length_m: float) -> tuple[np.ndarray, list, list]:
    """The lane change's centerline, and the lanes it runs beside on either side (for the
    splits): from `start_m` along the lanes through `from_lane` (measured from its start, so
    negative before it), blended over `length_m` into the lanes through `to_lane`."""
    def through(lane_id, back_m, ahead_m):
        back = chain(lanes, lane_id, back_m, ahead=False)[:-1]
        return back + chain(lanes, lane_id, ahead_m, ahead=True), length(polyline(lanes, back)) \
            if back else 0.0

    from_ids, offset = through(from_lane, max(-start_m, 0.0) + AROUND_M,
                               start_m + length_m + AROUND_M)
    to_ids, _ = through(to_lane, length_m + AROUND_M, AROUND_M)
    a_line, b_line = polyline(lanes, from_ids), polyline(lanes, to_ids)
    if not 0.0 <= offset + start_m <= length(a_line) - length_m:
        raise ValueError(f"the change runs past the lanes through {from_lane}")
    tau = np.linspace(0.0, 1.0, max(3, math.ceil(length_m / SPACING_M)))
    a = points_at(a_line, offset + start_m + tau * length_m)
    b = np.array([points_at(b_line, project(b_line, p)[1]) for p in a])
    weight = (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)[:, None]
    return (1 - weight) * a + weight * b, from_ids, to_ids


def _offset(centerline: np.ndarray, side: float) -> np.ndarray:
    heading = chord_headings(centerline, 1.0)
    return centerline + side * np.column_stack([-np.sin(heading), np.cos(heading)])


def _cut_at(xy: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    at = project(xy, point)[1]
    return cut(xy, 0.0, at), cut(xy, at, length(xy))


def _relinked(lane: Lane, old: str, new: str) -> Lane:
    def swap(links):
        return tuple(Connection(new, "Forward") if c.lane_id == old else c for c in links)
    return Lane(lane.lane_id, lane.lane_type, lane.centerline, lane.left, lane.right,
                swap(lane.successors), swap(lane.predecessors), lane.travel_direction)


def split(lanes: dict[str, Lane], lane_id: str, point: np.ndarray) -> str:
    """Splits the lane at the point nearest `point` (in place): the first part keeps the id and
    its predecessors, the second (`<id>:tail`, returned) its successors."""
    lane = forward(lanes[lane_id])
    tail_id = f"{lane_id}:tail"
    at = points_at(lane.centerline, project(lane.centerline, point)[1])
    (c_head, c_tail), (l_head, l_tail), (r_head, r_tail) = (
        _cut_at(xy, at) for xy in (lane.centerline, lane.left, lane.right))
    for next_id in (c.lane_id for c in lane.successors):
        lanes[next_id] = _relinked(lanes[next_id], lane_id, tail_id)
    lanes[tail_id] = Lane(tail_id, lane.lane_type, c_tail, l_tail, r_tail, lane.successors,
                          (Connection(lane_id, "Forward"),), "Forward")
    lanes[lane_id] = Lane(lane_id, lane.lane_type, c_head, l_head, r_head,
                          (Connection(tail_id, "Forward"),), lane.predecessors, "Forward")
    return tail_id


def _link(lanes: dict[str, Lane], lane_id: str, added: str, as_successor: bool) -> None:
    lane = forward(lanes[lane_id])
    link = (Connection(added, "Forward"),)
    lanes[lane_id] = Lane(lane_id, lane.lane_type, lane.centerline, lane.left, lane.right,
                          lane.successors + link if as_successor else lane.successors,
                          lane.predecessors if as_successor else lane.predecessors + link,
                          "Forward")


def _add(city_map: CityMap, lanes: dict[str, Lane], added_id: str, centerline: np.ndarray,
         width: float, before: str, after: str) -> CityMap:
    """The added lane from the end of `before` to the start of `after`, in the junction of the
    map's other lanes into `after`."""
    _link(lanes, before, added_id, as_successor=True)
    _link(lanes, after, added_id, as_successor=False)
    lanes[added_id] = Lane(added_id, "Driving", centerline, _offset(centerline, width / 2),
                           _offset(centerline, -width / 2), (Connection(after, "Forward"),),
                           (Connection(before, "Forward"),), "Forward")
    others = {c.lane_id for c in lanes[after].predecessors} - {added_id}
    junctions = {k: (Junction(j.junction_id, j.outlines, j.lane_ids + (added_id,))
                     if others & set(j.lane_ids) else j)
                 for k, j in city_map.junctions.items()}
    return CityMap(lanes, junctions, city_map.parking_spaces, city_map.gates)


def _width(lane: Lane) -> float:
    return float(np.linalg.norm(lane.left[-1] - lane.right[-1]))


def add_turn(city_map: CityMap, name: str, from_lane: str, to_lane: str, entry_m: float,
             exit_m: float) -> CityMap:
    lanes = dict(city_map.lanes)
    approach = forward(lanes[from_lane])
    centerline, at = turn_centerline(approach.centerline, forward(lanes[to_lane]).centerline,
                                     entry_m, exit_m)
    if at is not None:
        split(lanes, from_lane, points_at(approach.centerline, at))
    return _add(city_map, lanes, f"added:{name}", centerline, _width(approach), from_lane,
                to_lane)


def add_lane_change(city_map: CityMap, name: str, from_lane: str, to_lane: str,
                    start_m: float, length_m: float) -> CityMap:
    lanes = dict(city_map.lanes)
    centerline, from_ids, to_ids = lane_change_centerline(lanes, from_lane, to_lane, start_m,
                                                          length_m)
    leaves = _containing(lanes, from_ids, centerline[0])
    joins = _containing(lanes, to_ids, centerline[-1])
    width = _width(forward(lanes[leaves]))
    split(lanes, leaves, centerline[0])
    after = split(lanes, joins, centerline[-1])
    return _add(city_map, lanes, f"added:{name}", centerline, width, leaves, after)


def add_lanes(city_map: CityMap, added: dict) -> CityMap:
    for name, spec in added.items():
        kind, args = spec["kind"], (spec["from_lane"], spec["to_lane"])
        if kind == "turn":
            city_map = add_turn(city_map, name, *args, spec["entry_m"], spec["exit_m"])
        else:
            city_map = add_lane_change(city_map, name, *args, spec["start_m"],
                                       spec["length_m"])
    return city_map
