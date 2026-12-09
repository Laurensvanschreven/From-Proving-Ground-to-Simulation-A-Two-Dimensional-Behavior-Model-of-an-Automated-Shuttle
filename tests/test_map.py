"""The processed map describes the SmartCity GeoJSON completely and consistently."""
import os

import numpy as np
import pytest

from common import cache
from common.paths import MAP_CACHE_PATH, MAP_PATH
from preprocessing.map.build import REBUILD_COMMAND, build_map_cache, map_fingerprint
from preprocessing.map.read import read_map

pytestmark = pytest.mark.skipif(not os.path.exists(MAP_PATH), reason="SmartCity map not available")

LANE_TYPES = {"Driving", "Curb", "Sidewalk", "Restricted", "Parking", "Raised Median", "Shoulder",
              "Biking", "Special 1"}


@pytest.fixture(scope="module")
def city_map():
    return read_map(MAP_PATH)


def test_all_lanes_junctions_and_parking_spaces_are_read(city_map):
    assert len(city_map.lanes) == 3029
    assert len(city_map.junctions) == 54
    assert len(city_map.parking_spaces) == 112
    assert {lane.lane_type for lane in city_map.lanes.values()} == LANE_TYPES


def test_every_connection_points_to_a_lane(city_map):
    for lane in city_map.lanes.values():
        for connection in lane.successors + lane.predecessors:
            assert connection.lane_id in city_map.lanes
            assert connection.direction in ("Forward", "Backward")


def test_only_the_known_single_point_lanes_are_degenerate(city_map):
    # the file holds 12 lanes that are a single point; other lanes connect through them
    points = [lane for lane in city_map.lanes.values() if len(lane.centerline) < 2]
    assert len(points) == 12
    for lane in city_map.lanes.values():
        if len(lane.centerline) >= 2:
            assert len(lane.left) >= 2 and len(lane.right) >= 2


def test_boundaries_run_along_their_lane(city_map):
    for lane in city_map.lanes.values():
        if len(lane.centerline) < 2:
            continue
        along = lane.centerline[-1] - lane.centerline[0]
        # the map has lanes and boundary pieces of a few centimeters; their direction is noise
        if np.linalg.norm(along) < 1.0:
            continue
        for boundary in (lane.left, lane.right):
            chord = boundary[-1] - boundary[0]
            if np.linalg.norm(chord) >= 1.0:
                assert np.dot(along, chord) > 0.0


def test_everything_lies_on_the_site(city_map):
    points = np.vstack([lane.centerline for lane in city_map.lanes.values()]
                       + [space.outline for space in city_map.parking_spaces.values()])
    assert points[:, 0].min() > 600 and points[:, 0].max() < 1100
    assert points[:, 1].min() > 1400 and points[:, 1].max() < 2100


def test_junction_outlines_are_closed_polygons(city_map):
    for junction in city_map.junctions.values():
        assert junction.outlines
        for outline in junction.outlines:
            assert len(outline) >= 4


def test_parking_spaces_are_closed_with_the_entry_on_the_outline(city_map):
    for space in city_map.parking_spaces.values():
        outline = space.outline
        assert len(outline) >= 4 and np.allclose(outline[0], outline[-1])
        a, b = outline[:-1], outline[1:]
        t = np.clip(np.einsum("ij,ij->i", space.entry - a, b - a)
                    / np.einsum("ij,ij->i", b - a, b - a), 0.0, 1.0)
        gap = np.linalg.norm(a + t[:, None] * (b - a) - space.entry, axis=1).min()
        assert gap < 0.2


def test_stale_map_cache_stops_with_the_rebuild_command():
    build_map_cache()
    assert cache.load(MAP_CACHE_PATH, map_fingerprint(), REBUILD_COMMAND)
    with pytest.raises(cache.StaleCacheError, match="python -m preprocessing"):
        cache.load(MAP_CACHE_PATH, cache.fingerprint(MAP_PATH, "another version"),
                   REBUILD_COMMAND)


# ---- lanes the map lacks (preprocessing/map/added_lanes.py) ----------------------------------

from common.geometry import chord_curvature, length  # noqa: E402
from common.map_format import CityMap, Connection, Lane  # noqa: E402
from preprocessing.map.added_lanes import (add_lane_change, add_lanes, add_turn,  # noqa: E402
                                           load_added)


def straight(lane_id, start, end, direction="Forward", successors=(), predecessors=()):
    centerline = np.linspace(start, end, 21)
    side = np.array([-(end[1] - start[1]), end[0] - start[0]]) / np.linalg.norm(
        np.subtract(end, start))
    return Lane(lane_id, "Driving", centerline, centerline + 1.5 * side, centerline - 1.5 * side,
                successors, predecessors, direction)


def crossing() -> CityMap:
    """An approach from the north, drawn against its travel (Backward), ending 10 m before a
    corner at (0, 0); straight on through lane "on"; the departure east from (25, 0)."""
    approach = straight("in", (0.0, 10.0), (0.0, 60.0), "Backward",
                        predecessors=(Connection("on", "Forward"),))
    return CityMap({"in": approach,
                    "on": straight("on", (0.0, 10.0), (0.0, -30.0),
                                   predecessors=(Connection("in", "Backward"),)),
                    "out": straight("out", (25.0, 0.0), (60.0, 0.0))}, {}, {})


def test_an_added_turn_splits_the_approach_and_keeps_its_other_links():
    city_map = add_turn(crossing(), "test", "in", "out", entry_m=15.0, exit_m=10.0)
    head, tail, turn = (city_map.lanes[k] for k in ("in", "in:tail", "added:test"))
    assert head.travel_direction == tail.travel_direction == "Forward"
    assert length(head.centerline) == pytest.approx(45.0) and head.centerline[-1] == \
        pytest.approx([0.0, 15.0])
    assert length(tail.centerline) == pytest.approx(5.0)
    assert [c.lane_id for c in head.successors] == ["in:tail", "added:test"]
    assert [c.lane_id for c in tail.successors] == ["on"]
    assert [c.lane_id for c in city_map.lanes["on"].predecessors] == ["in:tail"]
    assert [c.lane_id for c in turn.successors] == ["out"]
    assert "added:test" in [c.lane_id for c in city_map.lanes["out"].predecessors]
    # the Bezier from 15 m before the corner to 10 m after it, then straight to the departure
    assert turn.centerline[0] == pytest.approx([0.0, 15.0])
    assert turn.centerline[-1] == pytest.approx([25.0, 0.0])
    assert np.abs(turn.centerline[:, 1]).min() == pytest.approx(0.0, abs=1e-9)


def test_an_added_turn_within_the_gap_leaves_the_approach_whole():
    city_map = add_turn(crossing(), "test", "in", "out", entry_m=8.0, exit_m=10.0)
    assert "in:tail" not in city_map.lanes
    assert city_map.lanes["added:test"].centerline[0] == pytest.approx([0.0, 8.0])


@pytest.fixture(scope="module")
def corrected_map(city_map):
    return add_lanes(city_map, load_added())


def test_the_corrected_map_stays_consistent(corrected_map):
    test_every_connection_points_to_a_lane(corrected_map)
    test_boundaries_run_along_their_lane(corrected_map)
    # the turn with the approach's tail; each lane change with the tails of the lanes it splits
    assert len(corrected_map.lanes) == 3029 + 2 + 3 * 3


def test_junction_1099_turn_is_drivable_and_routed(corrected_map):
    from common.scenario import Pose
    from shuttle_sim.config import RouteConfig
    from shuttle_sim.planning.route.lane_graph import build_lane_graph
    from shuttle_sim.planning.route.search import plan_route
    from shuttle_sim.planning.route.snap import snap

    turn = corrected_map.lanes["added:junction_1099"]
    assert 1 / np.abs(chord_curvature(turn.centerline, 1.0)).max() > 5.17   # the path's target
    graph = build_lane_graph(corrected_map)
    start, goal = Pose(763.0, 1700.0, -np.pi / 2), Pose(800.0, 1665.1, 0.0)   # south, then east
    route = plan_route(graph, snap(graph, start, RouteConfig())[0],
                       snap(graph, goal, RouteConfig()))
    assert "added:junction_1099" in [node_id for node_id, _, _ in route.pieces]
    assert route.length_m < 80.0                               # the turn, not round the block


def test_the_fit_reproduces_the_stored_legs(city_map):
    from common.paths import RECORDINGS_DIR
    from fitting.added_lanes.fit import drives, fit_turn, shifts
    from preprocessing.map.added_lanes import forward
    if not os.path.isdir(RECORDINGS_DIR):
        pytest.skip("recordings not available")
    turn = load_added()["junction_1099"]
    result = fit_turn(forward(city_map.lanes[turn["from_lane"]]).centerline,
                      forward(city_map.lanes[turn["to_lane"]]).centerline, drives("calibration"),
                      shifts("junction_1099"))
    assert (result["entry_m"], result["exit_m"]) == pytest.approx(
        (turn["entry_m"], turn["exit_m"]), abs=0.1)
    assert result["residual_m"] < 0.15


def two_lanes() -> CityMap:
    """Two parallel lanes 3.5 m apart, each drawn as two map lanes joined at x = 50."""
    return CityMap({"a1": straight("a1", (0.0, 0.0), (50.0, 0.0),
                                   successors=(Connection("a2", "Forward"),)),
                    "a2": straight("a2", (50.0, 0.0), (120.0, 0.0),
                                   predecessors=(Connection("a1", "Forward"),)),
                    "b1": straight("b1", (0.0, 3.5), (50.0, 3.5),
                                   successors=(Connection("b2", "Forward"),)),
                    "b2": straight("b2", (50.0, 3.5), (120.0, 3.5),
                                   predecessors=(Connection("b1", "Forward"),))}, {}, {})


def test_a_lane_change_splits_both_lanes_and_blends_between_them():
    city_map = add_lane_change(two_lanes(), "test", "a1", "b2", start_m=30.0, length_m=40.0)
    change = city_map.lanes["added:test"]
    assert change.centerline[0] == pytest.approx([30.0, 0.0])
    assert change.centerline[-1] == pytest.approx([70.0, 3.5])
    heading = np.arctan2(*np.diff(change.centerline, axis=0)[:, ::-1].T)
    assert abs(heading[0]) < 1e-3 and abs(heading[-1]) < 1e-3       # leaves and joins along
    # the quintic's peak curvature 5.77 d / L²
    assert np.abs(chord_curvature(change.centerline, 1.0)).max() == pytest.approx(
        5.77 * 3.5 / 40 ** 2, rel=0.03)
    assert [c.lane_id for c in city_map.lanes["a1"].successors] == ["a1:tail", "added:test"]
    assert [c.lane_id for c in city_map.lanes["a1:tail"].successors] == ["a2"]
    assert [c.lane_id for c in change.successors] == ["b2:tail"]
    assert "added:test" in [c.lane_id for c in city_map.lanes["b2:tail"].predecessors]
    assert city_map.lanes["b2"].centerline[-1] == pytest.approx([70.0, 3.5])


@pytest.mark.parametrize("name", ["lane_change_north", "lane_change_south_out",
                                  "lane_change_south_back"])
def test_the_recorded_lane_changes_are_routed(corrected_map, name):
    from common.geometry import points_at
    from common.scenario import Pose
    from preprocessing.map.added_lanes import chain, polyline
    from shuttle_sim.config import RouteConfig
    from shuttle_sim.planning.route.lane_graph import build_lane_graph
    from shuttle_sim.planning.route.search import plan_route
    from shuttle_sim.planning.route.snap import snap
    lanes, change = corrected_map.lanes, corrected_map.lanes[f"added:{name}"]
    before = polyline(lanes, chain(lanes, change.predecessors[0].lane_id, 40.0, ahead=False))
    after = polyline(lanes, chain(lanes, change.successors[0].lane_id, 40.0, ahead=True))

    def pose(xy, at):
        (x, y), (x2, y2) = points_at(xy, at), points_at(xy, at + 1.0)
        return Pose(float(x), float(y), float(np.arctan2(y2 - y, x2 - x)))
    start, goal = pose(before, length(before) - 30.0), pose(after, 30.0)
    graph = build_lane_graph(corrected_map)
    route = plan_route(graph, snap(graph, start, RouteConfig())[0],
                       snap(graph, goal, RouteConfig()))
    driven = {lane for node_id, _, _ in route.pieces for lane in graph.nodes[node_id].lane_ids}
    assert f"added:{name}" in driven
    assert route.length_m < 30.0 + length(change.centerline) + 30.0 + 5.0


def test_the_fit_reproduces_a_stored_lane_change(city_map):
    from common.paths import RECORDINGS_DIR
    from fitting.added_lanes.fit import drives, fit_lane_change, shifts
    if not os.path.isdir(RECORDINGS_DIR):
        pytest.skip("recordings not available")
    spec = load_added()["lane_change_north"]
    result = fit_lane_change(dict(city_map.lanes), spec["from_lane"], spec["to_lane"],
                             spec["start_m"], spec["length_m"],
                             drives("calibration"), shifts("lane_change_north"))
    assert (result["start_m"], result["length_m"]) == pytest.approx(
        (spec["start_m"], spec["length_m"]), abs=0.5)
