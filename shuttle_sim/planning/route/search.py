"""Shortest route on the lane graph (bidirectional Dijkstra, exact meters)."""
import heapq
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from common.geometry import cut
from shuttle_sim.planning.route.lane_graph import LaneGraph


class NoRouteError(Exception):
    pass


@dataclass(frozen=True)
class GraphPosition:
    node_id: str
    s_m: float          # distance along the segment's centerline


@dataclass(frozen=True)
class Route:
    pieces: tuple[tuple[str, float, float], ...]   # (node id, from s, to s) in driving order
    length_m: float
    nodes_settled: int = 0                          # search effort, both directions together

    def xy(self, graph: LaneGraph) -> np.ndarray:
        """The raw polyline along the pieces: the segments' own centerlines, not yet smoothed."""
        parts = [cut(graph.nodes[node_id].centerline, s_from, s_to)
                 for node_id, s_from, s_to in self.pieces]
        return np.vstack([p for p in parts if len(p)])


def _link_cost(graph: LaneGraph, from_id: str, to_id: str) -> float:
    """Cost of driving segment `from_id` to its end and on into `to_id`."""
    return graph.nodes[from_id].length_m


def plan_route(graph: LaneGraph, start: GraphPosition, goals: Sequence[GraphPosition],
               on_settle: Callable[[str, bool], None] | None = None) -> Route:
    """`on_settle(node_id, forward)`, if given, is called for every segment the search settles,
    in order, to show how the search spreads."""
    nodes = graph.nodes
    start_rest = nodes[start.node_id].length_m - start.s_m

    df, db = {}, {}                    # labels
    pf, pb = {}, {}                    # forward predecessor, backward successor
    open_f, open_b = [], []
    for v in nodes[start.node_id].successors:
        # only the rest of the start segment is driven, plus what the link costs beyond its length
        cost = start_rest + _link_cost(graph, start.node_id, v) - nodes[start.node_id].length_m
        if cost < df.get(v, math.inf):
            df[v], pf[v] = cost, None
            heapq.heappush(open_f, (cost, v))
    goal_s = {}
    for goal in goals:
        if goal.s_m < goal_s.get(goal.node_id, math.inf):
            goal_s[goal.node_id] = goal.s_m
            db[goal.node_id], pb[goal.node_id] = goal.s_m, None
            heapq.heappush(open_b, (goal.s_m, goal.node_id))

    best, meet = math.inf, None
    direct = goal_s.get(start.node_id)
    if direct is not None and direct >= start.s_m:
        best, meet = direct - start.s_m, "direct"
    for v in df.keys() & db.keys():
        if df[v] + db[v] < best:
            best, meet = df[v] + db[v], v

    done_f, done_b = set(), set()
    while open_f and open_b and open_f[0][0] + open_b[0][0] < best:
        forward = open_f[0][0] <= open_b[0][0]
        heap, labels, other, done = ((open_f, df, db, done_f) if forward
                                     else (open_b, db, df, done_b))
        cost, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if on_settle is not None:
            on_settle(u, forward)
        for v in (nodes[u].successors if forward else nodes[u].predecessors):
            step = _link_cost(graph, u, v) if forward else _link_cost(graph, v, u)
            if cost + step < labels.get(v, math.inf):
                labels[v] = cost + step
                (pf if forward else pb)[v] = u
                heapq.heappush(heap, (cost + step, v))
                if v in other and labels[v] + other[v] < best:
                    best, meet = labels[v] + other[v], v

    if meet is None:
        raise NoRouteError(f"no route from {start} to any of {list(goals)}")
    if meet == "direct":
        return Route(((start.node_id, start.s_m, direct),), best, len(done_f) + len(done_b))
    return Route(_pieces(graph, start, goal_s, pf, pb, meet), best, len(done_f) + len(done_b))


def _pieces(graph: LaneGraph, start: GraphPosition, goal_s: dict[str, float], pf: dict, pb: dict,
            meet: str) -> tuple[tuple[str, float, float], ...]:
    """The segments from the start to the goal through the meeting segment."""
    before = []
    node = meet
    while node is not None:
        before.append(node)
        node = pf.get(node)
    after = []
    node = pb.get(meet)
    while node is not None:
        after.append(node)
        node = pb.get(node)
    chain = before[::-1] + after            # segments entered at their start, in driving order
    pieces = [(start.node_id, start.s_m, graph.nodes[start.node_id].length_m)]
    pieces += [(node_id, 0.0, graph.nodes[node_id].length_m) for node_id in chain[:-1]]
    pieces.append((chain[-1], 0.0, goal_s[chain[-1]]))
    return tuple(pieces)
