"""Reading a recording and where its drive starts and ends (preprocessing/recordings/)."""
import math
import os

import numpy as np
import pytest

from common.paths import RECORDINGS_DIR
from common.scenario import Track
from preprocessing.recordings.read import read_recording, smooth
from preprocessing.recordings.sync import (cut, drive_end, fill_launch, first_stop, launch,
                                           split_at_gaps)

DT = 0.05                                 # 20 Hz, as recorded


def speeds(*pieces) -> tuple[np.ndarray, np.ndarray]:
    """A speed trace from (duration, speed at its end) pieces, linear in between; from rest."""
    t, v = [0.0], [0.0]
    for duration, end in pieces:
        steps = int(round(duration / DT))
        t += list(t[-1] + DT * np.arange(1, steps + 1))
        v += list(np.linspace(v[-1], end, steps + 1)[1:])
    return np.array(t), np.array(v)


def test_a_launch_from_rest_is_where_the_speed_leaves_rest():
    t, v = speeds((3, 0), (5, 5), (10, 5))
    assert launch(t, v) == (pytest.approx(3.05, abs=DT), False)


def test_a_creep_before_the_real_launch_is_not_the_launch():
    t, v = speeds((2, 0), (1, 0.5), (1, 0), (3, 0), (5, 5), (10, 5))
    assert launch(t, v)[0] == pytest.approx(7.05, abs=DT)


def test_a_recording_starting_on_the_ramp_extrapolates_the_launch():
    t, v = speeds((1, 1), (4, 5), (10, 5))           # 1 m/s^2 ramp, launch at 0
    t, v = t[t >= 1.0], v[t >= 1.0]                  # recorded from 1 s on
    t_launch, extrapolated = launch(t, v)
    assert extrapolated and t_launch == pytest.approx(0.0, abs=0.05)


def test_a_rolling_start_or_a_long_gap_has_no_launch():
    t, v = speeds((5, 5), (10, 5))
    assert launch(t[t >= 6], v[t >= 6]) is None        # already at cruise
    t, v = speeds((10, 5), (10, 5))
    assert launch(t[t >= 3], v[t >= 3]) is None        # on the ramp, but 3 s after the launch


def test_the_stop_is_the_first_return_to_rest():
    t, v = speeds((1, 0), (5, 5), (10, 5), (5, 0), (5, 0), (5, 5))
    # braking at 1 m/s^2, the speed is at rest (0.05 m/s) 0.05 s before zero
    assert first_stop(t, v, after=1.0) == pytest.approx(20.95, abs=1e-6)


def test_a_brake_release_bump_is_cut_at_the_first_dip():
    t, v = speeds((1, 0), (5, 5), (10, 5), (5, 0.07), (0.3, 0.25), (0.5, 0.0), (5, 0))
    assert first_stop(t, v, after=1.0) == pytest.approx(21.0, abs=DT)


def test_a_slow_crawl_is_not_a_stop():
    t, v = speeds((1, 0), (5, 5), (5, 0.1), (10, 0.1), (5, 5), (5, 0), (2, 0))
    assert first_stop(t, v, after=1.0) == pytest.approx(30.95, abs=1e-6)


def test_no_stop_when_the_recording_ends_moving():
    t, v = speeds((1, 0), (5, 5), (10, 5))
    assert first_stop(t, v, after=1.0) is None


def driven(t: np.ndarray, v: np.ndarray, backwards_after: float = np.inf) -> Track:
    """A drive along x at speed v (logged positive), in reverse from `backwards_after` on."""
    sign = np.where(t >= backwards_after, -1.0, 1.0)
    x = np.r_[0.0, np.cumsum(sign[1:] * v[1:] * np.diff(t))]
    return Track(t, x, np.zeros(len(t)), np.zeros(len(t)), v)


def test_a_drive_goes_on_after_a_short_stop_and_ends_at_a_long_one():
    # stops at 16 s, waits 5 s, drives on, stops at 36 s and waits 15 s before driving on again
    t, v = speeds((1, 0), (5, 5), (5, 5), (5, 0), (5, 0), (5, 5), (5, 5), (5, 0), (15, 0),
                  (5, 5), (5, 5))
    assert first_stop(t, v, after=1.0) == pytest.approx(15.95, abs=1e-6)
    assert drive_end(driven(t, v), after=1.0) == pytest.approx(35.95, abs=1e-6)


def test_a_drive_that_goes_on_to_the_end_of_the_recording_has_no_end():
    t, v = speeds((1, 0), (5, 5), (5, 0), (3, 0), (5, 5), (5, 5))
    assert drive_end(driven(t, v), after=1.0) is None


def test_reversing_after_a_stop_does_not_continue_the_drive():
    # stops at 11 s, waits 3 s, then reverses (repositioning for the next test)
    t, v = speeds((1, 0), (5, 5), (5, 0), (3, 0), (5, 2), (10, 2))
    assert drive_end(driven(t, v, backwards_after=14.0), after=1.0) == pytest.approx(10.95,
                                                                                       abs=1e-6)


def test_a_track_is_split_where_it_has_no_data():
    t = np.r_[np.arange(0.0, 5.0, DT), np.arange(8.0, 10.0, DT)]      # 3 s without data
    parts = split_at_gaps(Track(t, t, t, t, t))
    assert len(parts) == 2
    assert parts[0].t[-1] == pytest.approx(5.0 - DT) and parts[1].t[0] == pytest.approx(8.0)
    assert len(split_at_gaps(Track(t[:50], t[:50], t[:50], t[:50], t[:50]))) == 1


def test_filling_the_launch_drives_back_along_the_first_heading():
    t = np.arange(1.0, 5.0, DT)
    track = Track(t, 10 + (t ** 2 - 1) / 2, np.full(len(t), 2.0), np.zeros(len(t)), t.copy())
    filled = fill_launch(track, 0.0)
    assert filled.t[0] == 0.0 and np.allclose(np.diff(filled.t), DT)
    assert filled.speed[0] == 0.0 and filled.x[0] == pytest.approx(9.5)   # 0.5 m before
    assert np.all(np.diff(filled.x) > -1e-12) and np.all(filled.y == 2.0)


def test_cut_keeps_the_span_and_restarts_the_clock():
    t = np.arange(0.0, 10.0, DT)
    part = cut(Track(t, t, t, t, t), 2.0, 4.0)
    assert part.t[0] == pytest.approx(0.0) and part.t[-1] == pytest.approx(2.0)
    assert part.x[0] == pytest.approx(2.0)


# Drive time from launch to the first stop (None: no launch or no stop), checked by hand.
RECORDED = [
    ("intersection_yield_right/yield_wo_any_object_right_045.csv", False, 37.14),
    ("cut_in_30_kph/cut_in_091.csv", False, 23.30),        # brake-release bump before the stop
    ("cut_in/cut_in_085.csv", True, 39.01),                # starts on the ramp
    ("vehicle_with_2_pallet/vehicle_with_2_pallet_029.csv", True, None),   # 1 m/s, never stops
    ("vehicle_following/vehicle_following_001.csv", False, None),
    ("cut_in_30_kph/cut_in_095.csv", None, None),          # already at cruise speed
]


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
@pytest.mark.parametrize("name, extrapolated, drive_s", RECORDED)
def test_launch_and_stop_of_real_recordings(name, extrapolated, drive_s):
    ego, _, _ = read_recording(os.path.join(RECORDINGS_DIR, name))
    found = launch(ego.t, ego.speed)
    if extrapolated is None:
        assert found is None
        return
    t_launch, was_extrapolated = found
    assert was_extrapolated == extrapolated
    stop = first_stop(ego.t, ego.speed, t_launch)
    if drive_s is None:
        assert stop is None
    else:
        assert stop - t_launch == pytest.approx(drive_s, abs=0.1)


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
def test_a_recording_reads_both_vehicles_on_one_clock():
    ego, other, source = read_recording(os.path.join(RECORDINGS_DIR, "cut_in/cut_in_085.csv"))
    assert source == "gps"
    assert np.all(np.diff(ego.t) > 0) and np.median(np.diff(ego.t)) == pytest.approx(DT)
    assert other is not None and abs(other.t[0] - ego.t[0]) < 60
    # the logged heading points along the driven direction
    step = np.hypot(np.diff(ego.x), np.diff(ego.y)) > 0.05
    driven = np.arctan2(np.diff(ego.y), np.diff(ego.x))[step]
    off = np.angle(np.exp(1j * (driven - ego.yaw[:-1][step])))
    assert np.median(np.abs(off)) < np.radians(5)


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
def test_the_range_puts_the_other_vehicle_where_its_gps_is():
    """Where both are logged, the other vehicle from the ego's range matches its GPS (a cut-in
    from the left, the lateral range positive to the right)."""
    import pandas as pd
    from preprocessing.recordings.read import _range_track, _track
    df = pd.read_csv(os.path.join(RECORDINGS_DIR, "cut_in/cut_in_081.csv"), low_memory=False)
    gps, ranged = _track(df, "Target "), _range_track(df)
    x, y = np.interp(ranged.t, gps.t, gps.x), np.interp(ranged.t, gps.t, gps.y)
    assert np.median(np.hypot(ranged.x - x, ranged.y - y)) < 0.1
    moving = gps.speed > 2.0
    assert np.median(np.abs(np.interp(gps.t[moving], ranged.t, ranged.speed) - gps.speed[moving])) < 0.2


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
def test_the_other_vehicle_is_put_on_the_egos_clock_by_gps_time():
    """yield_wo_any_object_right_051 logs the other vehicle's time from start of region 9.7 s
    off the ego's (their GPS times agree): on the ego's clock its GPS track lies where the ego's
    range measures it, at the same moments (0.24 m apart; 21.8 m on the region clocks)."""
    import pandas as pd
    from preprocessing.recordings.read import _range_track
    name = "intersection_yield_right/yield_wo_any_object_right_051.csv"
    _, other, _ = read_recording(os.path.join(RECORDINGS_DIR, name))
    ranged = _range_track(pd.read_csv(os.path.join(RECORDINGS_DIR, name), low_memory=False))
    x, y = np.interp(ranged.t, other.t, other.x), np.interp(ranged.t, other.t, other.y)
    assert np.median(np.hypot(ranged.x - x, ranged.y - y)) < 0.5


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
def test_a_run_without_the_other_vehicles_gps_takes_it_from_the_range():
    _, other, source = read_recording(os.path.join(RECORDINGS_DIR, "cut_in/cut_in_062.csv"))
    assert source == "range" and other is not None and len(other.t) > 100


def test_smoothing_keeps_a_straight_line_and_averages_noise():
    t = np.arange(0.0, 10.0, DT)
    noise = np.random.default_rng(0).normal(0.0, 0.05, len(t))
    out = smooth(Track(t, t + noise, 2 * t, np.zeros(len(t)), np.ones(len(t))), 0.5)
    inner = slice(5, -5)
    assert np.std(out.x[inner] - t[inner]) < 0.5 * np.std(noise)
    assert out.y[inner] == pytest.approx(2 * t[inner])


# ---- goals (preprocessing/recordings/goals.py) -------------------------------------------------

from preprocessing.recordings.goals import (before_turnaround, continuation,  # noqa: E402
                                            continued_by, goal_run)


def line(x_from, x_to, y=0.0, backwards=False) -> Track:
    x = np.arange(x_from, x_to + 0.05, 0.5)
    if backwards:
        x = x[::-1]
    return Track(np.arange(len(x)) * 0.1, x, np.full(len(x), y),
                 np.full(len(x), np.pi if backwards else 0.0), np.ones(len(x)))


def test_a_run_driving_on_along_the_same_line_continues_it():
    assert continuation(line(0, 50), line(-10, 120)) == pytest.approx((10.0, 70.0))
    assert continuation(line(0, 50), line(10, 120)) == pytest.approx((10.0, 70.0))  # starts later
    assert continuation(line(0, 50), line(-10, 52)) is None             # not far enough on
    assert continuation(line(0, 50), line(40, 120)) is None             # too little in common
    assert continuation(line(0, 4), line(-10, 120)) == pytest.approx((10.0, 116.0))  # short
    assert continuation(line(0, 50), line(-10, 120, y=3.5)) is None     # the next lane
    assert continuation(line(0, 50), line(-10, 120, backwards=True)) is None


def test_the_goal_is_the_furthest_end_preferring_the_same_trip():
    drives = {"a": line(0, 50), "same_start": line(-5, 90), "longer": line(-100, 200),
              "other": line(0, 300, y=3.5)}
    assert continued_by("a", drives) == "same_start"
    del drives["same_start"]
    assert continued_by("a", drives) == "longer"
    assert continued_by("other", drives) is None


def test_the_goal_follows_runs_that_stopped_early_themselves():
    drives = {"a": line(0, 50), "b": line(0, 80), "c": line(-50, 200)}
    next_run = {name: continued_by(name, drives) for name in drives}
    assert next_run == {"a": "b", "b": "c", "c": None}
    assert goal_run("a", next_run) == "c" and goal_run("c", next_run) == "c"


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
def test_a_yield_run_stopping_at_the_line_gets_the_end_of_the_turn():
    from preprocessing.recordings.pipeline import load_cached
    scenario = load_cached("intersection_yield_arriving_vehicle_right/"
                           "yield_arriving_vehicle_right_063")
    assert scenario.recorded_end.y > 1677.0        # stopped before the approach lane ends
    assert scenario.goal.x > 800.0 and abs(scenario.goal.yaw) < 0.2   # east, after the turn


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
def test_a_scenario_loads_only_from_its_own_split():
    from shuttle_sim.world.scenario import WrongSplitError, load_scenario
    name = "cut_in/cut_in_054"
    assert load_scenario(name, "calibration").name == name
    with pytest.raises(WrongSplitError):
        load_scenario(name, "validation")


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
def test_no_validation_run_sets_the_goal_of_a_calibration_scenario():
    from preprocessing.recordings.pipeline import all_runs, load_cached
    splits = all_runs()
    for name, split in splits.items():
        if split == "calibration":
            source = load_cached(name).goal_from
            assert source is None or splits[source] == "calibration", name


NORMAL_STOP_MPS2 = 2.0     # between the normal stops (< 1) and the emergency brakes (> 3.4)


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
def test_every_goal_is_a_normal_stop_not_an_emergency_brake():
    """A goal is the end of a real trip: where a run stopped normally, its recording ended or it
    started to turn round, never where a run braked hard for the scenario."""
    from preprocessing.recordings.goals import final_braking
    from preprocessing.recordings.pipeline import all_runs, load_cached
    splits = all_runs()
    for name in (n for n, split in splits.items() if split == "calibration"):
        scenario = load_cached(name)
        end = load_cached(scenario.goal_from or name)
        gap = math.hypot(scenario.goal.x - end.recorded_end.x, scenario.goal.y - end.recorded_end.y)
        if gap > 0.1:
            continue                        # the goal is where that run starts to turn round
        assert final_braking(end.recorded_ego) < NORMAL_STOP_MPS2, (name, scenario.goal_from)


@pytest.mark.skipif(not os.path.isdir(RECORDINGS_DIR), reason="recordings not available")
def test_every_goal_lies_on_a_lane_the_route_search_can_snap_to():
    """A goal off the lanes leaves the route search without a destination: parallel_077 drives on
    after a stop into the turnaround at the south end, which the map does not have, and its end
    was the goal of 14 calibration runs."""
    from shuttle_sim.config import SimConfig
    from shuttle_sim.planning.route.lane_graph import build_lane_graph
    from shuttle_sim.planning.route.snap import snap
    from shuttle_sim.world.map import load_map
    from shuttle_sim.world.scenario import list_scenarios, load_scenario
    graph, cfg = build_lane_graph(load_map()), SimConfig().route
    for split in ("calibration", "validation"):
        for name in list_scenarios(split):
            assert snap(graph, load_scenario(name, split).goal, cfg), name


def test_a_drive_is_taken_up_to_where_it_turns_round():
    angle = np.linspace(0.0, np.pi, 40)
    x = np.r_[np.arange(0.0, 50.0, 0.5), 50 + 5 * np.sin(angle), np.arange(50.0, 0.0, -0.5)]
    y = np.r_[np.zeros(100), 5 - 5 * np.cos(angle), np.full(100, 10.0)]
    yaw = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    track = Track(np.arange(len(x)) * 0.1, x, y, yaw, np.ones(len(x)))
    trip = before_turnaround(track)
    assert trip.x[-1] == pytest.approx(50.0, abs=1.5) and abs(trip.y[-1]) < 0.5
    assert before_turnaround(line(0, 50)).x[-1] == pytest.approx(50.0)


def test_the_motion_starts_where_the_launch_shape_starts():
    from preprocessing.recordings.sync import ONSET_S, launch_shape, motion_start
    t = np.arange(0.0, 8.0, 0.05)
    speed, accel = launch_shape(t, 3.0, 0.8, 0.5)       # at rest, then 0.8 m/s³ up to 0.5 m/s²
    t_launch = 3.0 + np.sqrt(2 * 0.05 / 0.8)            # where the speed reaches 0.05 m/s
    start, estimated = motion_start(t, speed, accel, t_launch)
    assert not estimated and start == pytest.approx(3.0, abs=0.01)
    start, estimated = motion_start(t, speed, None, t_launch)
    assert estimated and start == pytest.approx(t_launch - ONSET_S)
    late = np.where(t < t_launch - 0.5, np.nan, accel)  # logged only from just before the launch
    assert motion_start(t, speed, late, t_launch) == (pytest.approx(t_launch - ONSET_S), True)
