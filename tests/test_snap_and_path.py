"""Poses snap onto the right lanes, and the path runs from the exact start pose to the exact goal
pose, easing on and off the lane within the curvature limit."""
import math
import os
import random
import warnings

import numpy as np
import pytest

from common.paths import MAP_PATH
from common.scenario import Pose
from common.params import load_params
from shuttle_sim.config import PathConfig, RouteConfig, SmoothingConfig
from common.geometry import arclength, chord_curvature, headings
from shuttle_sim.planning.path.path_builder import build_path, eased_path, target_radius_m
from shuttle_sim.planning.route.lane_graph import LaneGraph, LaneNode
from shuttle_sim.planning.route.search import GraphPosition, NoRouteError, plan_route
from shuttle_sim.planning.route.snap import SnapError, snap

ROUTE, PATH, SMOOTHING = RouteConfig(), PathConfig(), SmoothingConfig()


def graph_of(centerlines: dict[str, list], links: list[tuple[str, str]] = ()) -> LaneGraph:
    nodes = {}
    for node_id, points in centerlines.items():
        c = np.array(points, float)
        nodes[node_id] = LaneNode(
            lane_id=node_id, lane_type="Driving", centerline=c,
            length_m=float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()), bidirectional=False,
            successors=tuple(b for a, b in links if a == node_id),
            predecessors=tuple(a for a, b in links if b == node_id),
            lane_ids=(node_id,), lane_starts_m=(0.0,))
    return LaneGraph(nodes=nodes, segment_of={k: (k, 0.0) for k in nodes})


def test_snap_projects_perpendicularly():
    graph = graph_of({"A": [[0, 0], [10, 0]]})
    assert snap(graph, Pose(4.0, 1.2, 0.0), ROUTE) == [GraphPosition("A", pytest.approx(4.0))]


def test_snap_rejects_the_opposite_lane():
    graph = graph_of({"back": [[10, 0], [0, 0]]})
    with pytest.raises(SnapError):
        snap(graph, Pose(4.0, 0.5, 0.0), ROUTE)


def test_snap_keeps_lanes_meeting_at_a_split_but_not_the_neighbor_lane():
    graph = graph_of({"straight": [[0, 0], [20, 0]], "turning": [[0, 0.2], [20, 6]],
                      "neighbor": [[0, 3.5], [20, 3.5]]})
    candidates = snap(graph, Pose(1.0, 0.3, 0.0), ROUTE)
    assert [c.node_id for c in candidates] == ["straight", "turning"]   # best aligned first


def test_snap_fails_when_nothing_is_near():
    graph = graph_of({"A": [[0, 0], [10, 0]]})
    with pytest.raises(SnapError):
        snap(graph, Pose(4.0, 5.0, 0.0), ROUTE)


def straight_graph():
    return graph_of({"A": [[0, 0], [200, 0]]})


def straight_route(graph, start: Pose, goal: Pose):
    return plan_route(graph, snap(graph, start, ROUTE)[0], snap(graph, goal, ROUTE))


def drivable(graph, route, start, goal):
    return build_path(graph, route, start, goal, PATH, SMOOTHING, load_params("vehicle"),
                      load_params("path"))


def test_eased_path_starts_and_ends_at_the_poses():
    graph = straight_graph()
    start, goal = Pose(10.0, 1.0, math.radians(5)), Pose(150.0, -0.5, math.radians(-3))
    xy = eased_path(graph, straight_route(graph, start, goal), start, goal, PATH)
    assert xy[0] == pytest.approx([start.x, start.y]) and xy[-1] == pytest.approx([goal.x, goal.y])
    heading = headings(xy)
    assert heading[0] == pytest.approx(start.yaw, abs=math.radians(0.5))
    assert np.diff(arclength(xy)).max() <= 1.5 * PATH.spacing_m


def test_eases_stay_within_the_curvature_limit_and_join_the_centerline():
    graph = straight_graph()
    start, goal = Pose(10.0, 1.0, 0.0), Pose(150.0, -0.5, 0.0)
    xy = eased_path(graph, straight_route(graph, start, goal), start, goal, PATH)
    assert np.abs(chord_curvature(xy, 1.0)).max() <= PATH.ease_max_curvature * 1.05
    middle = (xy[:, 0] > 70) & (xy[:, 0] < 90)
    assert np.abs(xy[middle, 1]).max() < 1e-9


def test_an_ease_is_shortened_before_a_turn_and_reported():
    graph = graph_of({"A": [[0, 0], [15, 0]], "B": [[15, 0], [15, 100]]}, [("A", "B")])
    start, goal = Pose(2.0, 1.0, 0.0), Pose(15.0, 80.0, math.pi / 2)
    route = plan_route(graph, snap(graph, start, ROUTE)[0], snap(graph, goal, ROUTE))
    with pytest.warns(UserWarning, match="start ease shortened"):
        xy = eased_path(graph, route, start, goal, PATH)
    assert xy[0] == pytest.approx([start.x, start.y])


def test_the_drivable_path_keeps_the_poses_and_even_waypoints():
    graph = straight_graph()
    start, goal = Pose(10.0, 1.0, math.radians(5)), Pose(150.0, -0.5, math.radians(-3))
    path = drivable(graph, straight_route(graph, start, goal), start, goal)
    assert (path.x[0], path.y[0]) == pytest.approx((start.x, start.y), abs=1e-3)
    assert (path.x[-1], path.y[-1]) == pytest.approx((goal.x, goal.y), abs=1e-3)
    assert path.yaw[0] == pytest.approx(start.yaw, abs=math.radians(1))
    assert np.ptp(np.diff(path.s)) < 1e-4          # even to 0.1 mm
    assert np.diff(path.s)[0] == pytest.approx(PATH.spacing_m, rel=0.01)


def test_the_drivable_path_widens_a_corner_tighter_than_the_shuttle_can_steer():
    graph = graph_of({"A": [[0, 0], [30, 0]], "B": [[30, 0], [30, 30]]}, [("A", "B")])
    start, goal = Pose(2.0, 0.0, 0.0), Pose(30.0, 28.0, math.pi / 2)
    path = drivable(graph, straight_route(graph, start, goal), start, goal)
    smallest = 1 / np.abs(path.curvature).max()
    assert smallest >= target_radius_m(load_params("vehicle"), SMOOTHING) * 0.97


@pytest.mark.skipif(not os.path.exists(MAP_PATH), reason="SmartCity map not available")
def test_random_poses_on_the_map_give_continuous_drivable_paths():
    from preprocessing.map.read import read_map
    from shuttle_sim.planning.route.lane_graph import build_lane_graph
    graph = build_lane_graph(read_map(MAP_PATH))
    ids = [k for k, n in graph.nodes.items() if not n.bidirectional and n.length_m > 5]
    rng = random.Random(4)

    def pose_on(node_id):
        c = graph.nodes[node_id].centerline
        s = arclength(c)
        at = rng.uniform(0.2, 0.8) * s[-1]
        k = min(int(np.searchsorted(s, at)), len(c) - 1)
        heading = math.atan2(c[k, 1] - c[k - 1, 1], c[k, 0] - c[k - 1, 0])
        side = rng.uniform(-1.5, 1.5)
        return Pose(np.interp(at, s, c[:, 0]) - side * math.sin(heading),
                    np.interp(at, s, c[:, 1]) + side * math.cos(heading),
                    heading + math.radians(rng.uniform(-20, 20)))

    built = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # eases shortened by the harsh random poses
        for _ in range(30):
            start, goal = pose_on(rng.choice(ids)), pose_on(rng.choice(ids))
            try:
                route = plan_route(graph, snap(graph, start, ROUTE)[0], snap(graph, goal, ROUTE))
            except NoRouteError:
                continue
            path = drivable(graph, route, start, goal)
            built += 1
            assert np.ptp(np.diff(path.s)) < 1e-4          # even to 0.1 mm
            assert (path.x[0], path.y[0]) == pytest.approx((start.x, start.y), abs=1e-2)
            assert (path.x[-1], path.y[-1]) == pytest.approx((goal.x, goal.y), abs=1e-2)
    assert built > 15
