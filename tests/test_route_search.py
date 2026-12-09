"""The route search finds the shortest route, in exact meters, between positions on segments."""
import heapq
import math
import os
import random

import numpy as np
import pytest

from common.paths import MAP_PATH
from shuttle_sim.planning.route.lane_graph import LaneGraph, LaneNode
from shuttle_sim.planning.route.search import GraphPosition, NoRouteError, plan_route


def graph_of(lengths: dict[str, float], links: list[tuple[str, str]]) -> LaneGraph:
    """Straight segments of the given lengths, linked as listed."""
    nodes = {}
    for node_id, length in lengths.items():
        nodes[node_id] = LaneNode(
            lane_id=node_id, lane_type="Driving",
            centerline=np.array([[0.0, 0.0], [length, 0.0]]), length_m=length,
            bidirectional=False,
            successors=tuple(b for a, b in links if a == node_id),
            predecessors=tuple(a for a, b in links if b == node_id),
            lane_ids=(node_id,), lane_starts_m=(0.0,))
    return LaneGraph(nodes=nodes, segment_of={k: (k, 0.0) for k in nodes})


def test_cost_counts_only_the_meters_driven():
    graph = graph_of({"A": 10, "B": 20, "C": 5}, [("A", "B"), ("B", "C")])
    route = plan_route(graph, GraphPosition("A", 4.0), [GraphPosition("C", 3.0)])
    assert route.length_m == pytest.approx(6 + 20 + 3)
    assert route.pieces == (("A", 4.0, 10), ("B", 0.0, 20), ("C", 0.0, 3.0))


def test_goal_ahead_on_the_start_segment():
    graph = graph_of({"A": 10, "B": 20}, [("A", "B"), ("B", "A")])
    route = plan_route(graph, GraphPosition("A", 2.0), [GraphPosition("A", 7.0)])
    assert route.pieces == (("A", 2.0, 7.0),)
    assert route.length_m == pytest.approx(5.0)


def test_goal_behind_the_start_is_reached_by_driving_round():
    graph = graph_of({"A": 10, "B": 15}, [("A", "B"), ("B", "A")])
    route = plan_route(graph, GraphPosition("A", 7.0), [GraphPosition("A", 2.0)])
    assert route.pieces == (("A", 7.0, 10), ("B", 0.0, 15), ("A", 0.0, 2.0))
    assert route.length_m == pytest.approx(3 + 15 + 2)


def test_the_cheapest_of_several_goals_wins():
    graph = graph_of({"A": 10, "B": 20, "D": 5}, [("A", "B"), ("A", "D")])
    route = plan_route(graph, GraphPosition("A", 0.0),
                       [GraphPosition("B", 12.0), GraphPosition("D", 4.0)])
    assert route.pieces[-1] == ("D", 0.0, 4.0)      # 10 + 4 m, against 10 + 12 m to B
    assert route.length_m == pytest.approx(14.0)


def test_a_shorter_detour_beats_a_longer_direct_link():
    graph = graph_of({"A": 1, "long": 50, "x": 5, "y": 5, "G": 1},
                     [("A", "long"), ("long", "G"), ("A", "x"), ("x", "y"), ("y", "G")])
    route = plan_route(graph, GraphPosition("A", 0.0), [GraphPosition("G", 1.0)])
    assert [p[0] for p in route.pieces] == ["A", "x", "y", "G"]


def test_an_unreachable_goal_raises():
    graph = graph_of({"A": 10, "B": 10}, [("B", "A")])
    with pytest.raises(NoRouteError):
        plan_route(graph, GraphPosition("A", 1.0), [GraphPosition("B", 1.0)])


def test_route_polyline_follows_the_pieces():
    graph = graph_of({"A": 10, "B": 20}, [("A", "B")])
    route = plan_route(graph, GraphPosition("A", 4.0), [GraphPosition("B", 5.0)])
    xy = route.xy(graph)
    assert xy[0] == pytest.approx([4.0, 0.0])
    assert xy[-1] == pytest.approx([5.0, 0.0])


def dijkstra(graph: LaneGraph, start: GraphPosition, goals: list[GraphPosition]) -> float:
    """Plain one-directional Dijkstra over positions, as a reference."""
    nodes = graph.nodes
    best = min((g.s_m - start.s_m for g in goals
                if g.node_id == start.node_id and g.s_m >= start.s_m), default=math.inf)
    goal_s = {}
    for g in goals:
        goal_s[g.node_id] = min(goal_s.get(g.node_id, math.inf), g.s_m)
    dist, queue, done = {}, [], set()
    for v in nodes[start.node_id].successors:
        cost = nodes[start.node_id].length_m - start.s_m
        if cost < dist.get(v, math.inf):
            dist[v] = cost
            heapq.heappush(queue, (cost, v))
    while queue:
        cost, u = heapq.heappop(queue)
        if u in done:
            continue
        done.add(u)
        if u in goal_s:
            best = min(best, cost + goal_s[u])
        for v in nodes[u].successors:
            if cost + nodes[u].length_m < dist.get(v, math.inf):
                dist[v] = cost + nodes[u].length_m
                heapq.heappush(queue, (dist[v], v))
    return best


@pytest.mark.skipif(not os.path.exists(MAP_PATH), reason="SmartCity map not available")
def test_matches_a_plain_dijkstra_on_the_map():
    from preprocessing.map.read import read_map
    from shuttle_sim.planning.route.lane_graph import build_lane_graph
    graph = build_lane_graph(read_map(MAP_PATH))
    ids = [k for k, n in graph.nodes.items() if n.length_m > 0]
    rng = random.Random(7)
    routes = 0
    for _ in range(300):
        a = rng.choice(ids)
        start = GraphPosition(a, rng.uniform(0, graph.nodes[a].length_m))
        goals = [GraphPosition(b, rng.uniform(0, graph.nodes[b].length_m))
                 for b in rng.sample(ids, rng.choice([1, 2, 3]))]
        expected = dijkstra(graph, start, goals)
        try:
            route = plan_route(graph, start, goals)
        except NoRouteError:
            assert expected == math.inf
            continue
        routes += 1
        assert route.length_m == pytest.approx(expected, abs=1e-6)
        assert sum(to - frm for _, frm, to in route.pieces) == pytest.approx(route.length_m)
        for (u, _, _), (v, _, _) in zip(route.pieces, route.pieces[1:]):
            assert v in graph.nodes[u].successors
    assert routes > 150
