"""The lane graph holds every driveable centerline, follows the map's links, and merging
pieces into segments changes neither."""
import os

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from common.paths import MAP_PATH
from preprocessing.map.read import read_map
from shuttle_sim.planning.route.lane_graph import (STRAIGHT_TOLERANCE_M, LaneGraph,
                                                   lane_graph_from_map, merge_segments)

pytestmark = pytest.mark.skipif(not os.path.exists(MAP_PATH), reason="SmartCity map not available")


@pytest.fixture(scope="module")
def city_map():
    return read_map(MAP_PATH)


@pytest.fixture(scope="module")
def graph(city_map):
    return lane_graph_from_map(city_map)


@pytest.fixture(scope="module")
def segments(graph):
    return merge_segments(graph)


def largest_connected_part(graph: LaneGraph) -> set[str]:
    """The map lanes in the largest strongly connected part of the graph."""
    ids = list(graph.nodes)
    index = {node_id: i for i, node_id in enumerate(ids)}
    edges = np.array([(index[a], index[b]) for a, b in graph.edges()])
    matrix = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                        shape=(len(ids), len(ids)))
    _, labels = connected_components(matrix, directed=True, connection="strong")
    largest = np.bincount(labels).argmax()
    return {lane_id for node_id, label in zip(ids, labels) if label == largest
            for lane_id in graph.nodes[node_id].lane_ids}


def distance_to_line(line: np.ndarray, point: np.ndarray) -> float:
    a, b = line[:-1], line[1:]
    step = b - a
    t = np.clip(np.einsum("ij,ij->i", point - a, step)
                / np.maximum(np.einsum("ij,ij->i", step, step), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(a + t[:, None] * step - point, axis=1).min())


def test_every_driving_and_parking_lane_is_a_node(city_map, graph):
    expected = {lane.lane_id for lane in city_map.lanes_of_type("Driving", "Parking")}
    assert set(graph.nodes) == expected
    assert len(graph.nodes) == 1450 + 31


def test_edges_follow_the_map_links(graph):
    edges = graph.edges()
    driving = [(a, b) for a, b in edges if graph.nodes[a].lane_type == "Driving"]
    parking = [(a, b) for a, b in edges if graph.nodes[a].lane_type == "Parking"]
    assert len(driving) == 1589
    assert len(parking) == 22
    for a, b in edges:
        assert graph.nodes[a].lane_type == graph.nodes[b].lane_type
        assert a in graph.nodes[b].predecessors
    assert set(parking) == {(b, a) for a, b in parking}


def test_map_link_direction_agrees_with_travel_direction(city_map):
    # a link is traversed "Forward" exactly when both lanes travel the same way
    for lane in city_map.lanes_of_type("Driving"):
        for link in lane.successors + lane.predecessors:
            same = city_map.lanes[link.lane_id].travel_direction == lane.travel_direction
            assert (link.direction == "Forward") == same


def test_each_lane_ends_where_its_successor_starts(graph):
    for node in graph.nodes.values():
        if node.bidirectional or len(node.centerline) == 0:
            continue
        for next_id in node.successors:
            start = graph.nodes[next_id].centerline
            if len(start):
                assert np.linalg.norm(node.centerline[-1] - start[0]) < 1.0


def test_known_shape_of_the_driving_network(graph):
    driving = [n for n in graph.nodes.values() if n.lane_type == "Driving"]
    assert sum(not n.successors for n in driving) == 20
    assert sum(not n.predecessors for n in driving) == 26
    assert len(largest_connected_part(graph)) == 937


def test_every_lane_is_in_exactly_one_segment(graph, segments):
    lane_ids = [i for node in segments.nodes.values() for i in node.lane_ids]
    assert sorted(lane_ids) == sorted(graph.nodes)
    assert all(segments.segment_of[i][0] in segments.nodes for i in graph.nodes)
    driving = [n for n in segments.nodes.values() if n.lane_type == "Driving"]
    assert len(driving) == 470
    assert len(segments.edges()) == 631


def test_segments_never_merge_across_a_split_or_join(graph, segments):
    for node in segments.nodes.values():
        for a, b in zip(node.lane_ids, node.lane_ids[1:]):
            assert graph.nodes[a].successors == (b,)
            assert graph.nodes[b].predecessors == (a,)


def test_merging_keeps_every_link(graph, segments):
    first = {node.lane_ids[0]: node.lane_id for node in segments.nodes.values()}
    last = {node.lane_ids[-1]: node.lane_id for node in segments.nodes.values()}
    inside = {(a, b) for node in segments.nodes.values()
              for a, b in zip(node.lane_ids, node.lane_ids[1:])}
    at_ends = []
    for a, b in graph.edges():
        if (a, b) not in inside:
            assert a in last and b in first
            at_ends.append((last[a], first[b]))
    assert sorted(at_ends) == sorted(segments.edges())
    for a, b in segments.edges():
        assert a in segments.nodes[b].predecessors


def test_merging_keeps_the_connectivity(graph, segments):
    assert largest_connected_part(segments) == largest_connected_part(graph)
    for ends in ("successors", "predecessors"):
        before = {n.lane_id for n in graph.nodes.values() if not getattr(n, ends)}
        after = {n.lane_ids[0] if ends == "predecessors" else n.lane_ids[-1]
                 for n in segments.nodes.values() if not getattr(n, ends)}
        assert after == before


def test_segments_stay_on_the_map_lanes(graph, segments):
    for node in segments.nodes.values():
        if len(node.centerline) < 2:
            continue
        assert np.all(np.diff(node.lane_starts_m) >= 0.0)
        for lane_id in node.lane_ids:
            for point in graph.nodes[lane_id].centerline:
                assert distance_to_line(node.centerline, point) <= STRAIGHT_TOLERANCE_M + 1e-9
