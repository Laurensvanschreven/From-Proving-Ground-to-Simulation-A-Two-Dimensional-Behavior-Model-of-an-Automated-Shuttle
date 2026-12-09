"""Lane graph: driving and parking lanes as nodes, map links as edges, driving lanes merged
into segments between branches."""
import dataclasses
from dataclasses import dataclass, field

import numpy as np

import os

from common.map_format import CityMap, Lane
from common.geometry import length, project, without_repeats
from common.params import load_params
from common.paths import PARAMS_DIR

GRAPH_LANE_TYPES = ("Driving", "Parking")
# pieces within this of one straight line are merged into it
STRAIGHT_TOLERANCE_M = 0.2


@dataclass(frozen=True)
class LaneNode:
    lane_id: str                      # the first map lane of the node
    lane_type: str
    centerline: np.ndarray            # (n, 2), in the travel direction
    length_m: float
    bidirectional: bool
    successors: tuple[str, ...]
    predecessors: tuple[str, ...]
    lane_ids: tuple[str, ...]         # the map lanes the node is made of, in driving order
    lane_starts_m: tuple[float, ...]  # where each of them starts along the centerline


@dataclass(frozen=True)
class LaneGraph:
    nodes: dict[str, LaneNode]
    segment_of: dict[str, tuple[str, float]]   # map lane id -> (node id, start along it in m)
    # map lane id -> the shuttle's sideways offset from its centerline at its start and end
    offsets: dict[str, tuple[float, float]] = field(default_factory=dict)

    def edges(self) -> list[tuple[str, str]]:
        return [(node.lane_id, s) for node in self.nodes.values() for s in node.successors]


def build_lane_graph(city_map: CityMap, offsets: dict[str, float] | None = None) -> LaneGraph:
    """`offsets`: sideways offset per map lane; by default params/lane_offsets when enabled."""
    if offsets is None:
        offsets = lane_offsets()
    return merge_segments(lane_graph_from_map(city_map, offsets))


def lane_offsets() -> dict[str, float]:
    """params/lane_offsets when it exists and is enabled, else none."""
    if not os.path.exists(os.path.join(PARAMS_DIR, "lane_offsets.yaml")):
        return {}
    values = load_params("lane_offsets")
    return dict(values["offsets_m"]) if values.get("enabled") else {}


def _spread_offsets(offsets: dict[str, float], successors: dict, predecessors: dict
                    ) -> dict[str, tuple[float, float]]:
    """(offset at the start, at the end) of every lane: its own; else taken over along an
    unbranched road; else blended between the lanes before and after it."""
    known = {k: v for k, v in offsets.items() if k in successors}
    changed = True
    while changed:
        changed = False
        for lane_id in successors:
            if lane_id in known:
                continue
            before, after = predecessors[lane_id], successors[lane_id]
            if (len(before) == 1 and before[0] in known and len(successors[before[0]]) == 1):
                known[lane_id] = known[before[0]]
            elif (len(after) == 1 and after[0] in known and len(predecessors[after[0]]) == 1):
                known[lane_id] = known[after[0]]
            else:
                continue
            changed = True
    out = {k: (v, v) for k, v in known.items()}
    for lane_id in successors:
        if lane_id in out:
            continue
        before = [known[k] for k in predecessors[lane_id] if k in known]
        after = [known[k] for k in successors[lane_id] if k in known]
        if before or after:
            out[lane_id] = (float(np.mean(before)) if before else 0.0,
                            float(np.mean(after)) if after else 0.0)
    return out


def _next_lanes(lane: Lane) -> tuple[str, ...]:
    """Lanes a vehicle can drive into from `lane`."""
    if lane.travel_direction == "Forward":
        links = lane.successors
    elif lane.travel_direction == "Backward":
        links = lane.predecessors
    else:
        links = lane.successors + lane.predecessors
    return tuple(link.lane_id for link in links)


def _graph(nodes: list[LaneNode]) -> LaneGraph:
    segment_of = {lane_id: (node.lane_id, start)
                  for node in nodes for lane_id, start in zip(node.lane_ids, node.lane_starts_m)}
    return LaneGraph(nodes={node.lane_id: node for node in nodes}, segment_of=segment_of)


def lane_graph_from_map(city_map: CityMap, offsets: dict[str, float] | None = None) -> LaneGraph:
    """One node per driveable map lane, linked as in the map; `offsets`: the fitted sideways
    offset per map lane, spread to the lanes around them."""
    lanes = {lane.lane_id: lane for lane in city_map.lanes_of_type(*GRAPH_LANE_TYPES)}
    successors = {lane_id: [] for lane_id in lanes}
    predecessors = {lane_id: [] for lane_id in lanes}
    for lane_id, lane in lanes.items():
        for next_id in _next_lanes(lane):
            if next_id in lanes and next_id not in successors[lane_id]:
                successors[lane_id].append(next_id)
                predecessors[next_id].append(lane_id)

    # an offset fitted on a lane's tail applies to the whole lane when it is no longer split
    offsets = {k[:-len(":tail")] if k.endswith(":tail") and k not in lanes
               and k[:-len(":tail")] in lanes else k: v for k, v in (offsets or {}).items()}
    shift = {k: v for k, v in _spread_offsets(offsets, successors, predecessors).items()
             if lanes[k].lane_type == "Driving"}
    nodes = []
    for lane_id, lane in lanes.items():
        centerline = without_repeats(lane.centerline)
        if lane.travel_direction == "Backward":
            centerline = centerline[::-1].copy()
        nodes.append(LaneNode(
            lane_id=lane_id,
            lane_type=lane.lane_type,
            centerline=centerline,
            length_m=length(centerline),
            bidirectional=lane.travel_direction == "Undirected",
            successors=tuple(successors[lane_id]),
            predecessors=tuple(predecessors[lane_id]),
            lane_ids=(lane_id,),
            lane_starts_m=(0.0,),
        ))
    return dataclasses.replace(_graph(nodes), offsets=shift)


def _branch_free_runs(graph: LaneGraph) -> list[list[str]]:
    """One-way nodes grouped into runs with no branch or join; a closed ring is cut anywhere."""
    nodes = graph.nodes

    def continues(a: str) -> str | None:
        node = nodes[a]
        if node.bidirectional or len(node.successors) != 1:
            return None
        b = node.successors[0]
        return b if len(nodes[b].predecessors) == 1 else None

    following = {a: b for a in nodes if (b := continues(a)) is not None}
    preceded = set(following.values())
    runs, seen = [], set()
    starts = [a for a in nodes if a not in preceded] + [a for a in nodes if a in preceded]
    for start in starts:
        if start in seen:
            continue
        run = [start]
        seen.add(start)
        while (b := following.get(run[-1])) is not None and b not in seen:
            run.append(b)
            seen.add(b)
        runs.append(run)
    return runs


def _deviation(points: np.ndarray) -> float:
    """Largest distance of the points from the line through the first and the last one."""
    chord = points[-1] - points[0]
    length = np.linalg.norm(chord)
    if length < 1e-6:
        return float(np.linalg.norm(points - points[0], axis=1).max())
    normal = np.array([-chord[1], chord[0]]) / length
    return float(np.abs((points - points[0]) @ normal).max())


def _straightened(pieces: list[np.ndarray]) -> np.ndarray:
    """The pieces joined in order, each straight group of consecutive pieces as one line."""
    pieces = [p for p in pieces if len(p)]
    groups, group = [], [pieces[0]]
    for piece in pieces[1:]:
        if _deviation(np.vstack(group + [piece])) <= STRAIGHT_TOLERANCE_M:
            group.append(piece)
        else:
            groups.append(group)
            group = [piece]
    groups.append(group)
    out = []
    for group in groups:
        points = np.vstack(group)
        out.append(points[[0, -1]] if _deviation(points) <= STRAIGHT_TOLERANCE_M else points)
    return without_repeats(np.vstack(out))


def _merged_node(graph: LaneGraph, run: list[str], run_of: dict[str, str]) -> LaneNode:
    pieces = [graph.nodes[i] for i in run]
    centerline = _straightened([p.centerline for p in pieces])
    starts = [0.0]
    for piece in pieces[1:]:
        at = starts[-1]
        if len(piece.centerline) and len(centerline) >= 2:
            at = project(centerline, piece.centerline[0], s_from=at)[1]
        starts.append(at)
    first, last = pieces[0], pieces[-1]
    return LaneNode(
        lane_id=first.lane_id,
        lane_type=first.lane_type,
        centerline=centerline,
        length_m=length(centerline),
        bidirectional=first.bidirectional,
        successors=tuple(run_of[s] for s in last.successors),
        predecessors=tuple(run_of[p] for p in first.predecessors),
        lane_ids=tuple(i for p in pieces for i in p.lane_ids),
        lane_starts_m=tuple(float(s) for s in starts),
    )


def merge_segments(graph: LaneGraph) -> LaneGraph:
    """Joins the pieces of every branch-free run into one segment."""
    runs = _branch_free_runs(graph)
    run_of = {node_id: run[0] for run in runs for node_id in run}
    return dataclasses.replace(_graph([_merged_node(graph, run, run_of) for run in runs]),
                               offsets=graph.offsets)
