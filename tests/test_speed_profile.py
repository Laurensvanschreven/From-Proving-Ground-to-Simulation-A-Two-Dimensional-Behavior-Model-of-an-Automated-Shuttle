"""The speed profile: the base limit of cruise, turn plateaus, ramps and stop, each corner
rounded by the rule of its transition, never above the base."""
import math
import os

import numpy as np
import pytest

from shuttle_sim.planning.path.synthetic import path_from_pieces, straight
from common.params import load_params
from shuttle_sim.config import SpeedProfileConfig
from shuttle_sim.control.mpc import follow_profile
from shuttle_sim.planning.speed_profile import SpeedProfile, plateau_kmh, plateau_span

CFG = SpeedProfileConfig()
PARAMS = load_params("speed_profile")
CRUISE = PARAMS["cruise_kmh"] / 3.6
PLATEAU = PARAMS["plateau_kmh"] / 3.6
JERK = PARAMS["jerk_mps3"]


def corner(before_m: float = 120.0, after_m: float = 120.0,
           radius_m: float = 1 / PARAMS["turn_line"]["kappa"]):
    """A straight, a 90° arc of `radius_m` (curvature steps in, no transition), a straight; by
    default as sharp as the junction 1099 turn, where the plateau is plateau_kmh."""
    return path_from_pieces([(before_m, 0.0), (radius_m * math.pi / 2, 1 / radius_m),
                             (after_m, 0.0)])


def accel_and_jerk(path, v):
    accel = np.gradient(v ** 2 / 2, path.s)
    return accel, np.gradient(accel, path.s) * v


def test_never_above_the_base_and_each_rounding_at_most_its_rule():
    path = corner()
    profile = SpeedProfile(path, CFG, PARAMS)
    v = profile.static
    assert np.all(v ** 2 <= profile.base + 1e-9)
    _, jerk = accel_and_jerk(path, v)
    smooth = np.ones(len(v), bool)
    for c in profile.corners:                  # the steps are left out
        if not np.isfinite(c.jerk):
            smooth &= np.abs(path.s - c.s) > 1.0
        elif c.after > 0:                      # and the kink where a rise starts, where the
            smooth &= np.abs(path.s - c.s) > 0.25   # finite difference overshoots
    inner = smooth & (path.s > 1.0) & (path.s < path.s[-1] - 1.0)
    # the closed-form rounding holds its jerk at the corner's speed, so a little above elsewhere;
    # the rise from the plateau rounds over only 0.27 m (under three 0.1 m path steps), where the
    # finite-difference jerk overshoots by about a fifth
    assert np.abs(jerk[inner]).max() <= 1.2 * JERK


def test_a_straight_launches_cruises_and_stops_with_its_rules():
    path = straight()
    profile = SpeedProfile(path, CFG, PARAMS)
    assert profile.turns == []
    names = [c.transition for c in profile.corners]
    assert names == ["accelerating_constant", "constant_stopping", "braking_standstill"]
    v = profile.static
    assert v[0] == 0.0 and v[-1] == pytest.approx(0.0, abs=0.05)
    held = np.isclose(v, CRUISE, rtol=1e-6)        # between the two roundings (a 60 m path)
    assert np.count_nonzero(held) * np.median(np.diff(path.s)) >= 0.5 and v.max() <= CRUISE + 1e-9
    accel, _ = accel_and_jerk(path, v)
    # a step in s: the launch's onset covers only a few cm (4.5 cm at 0.774 m/s³), under one
    # path step; it is built in time, in the MPC's reference (follow_profile, test below)
    assert accel[1:20].min() == pytest.approx(PARAMS["launch_mps2"], rel=1e-3)
    braking = (path.s > path.s[-1] - 15) & (path.s < path.s[-1] - 3)
    assert accel[braking] == pytest.approx(-PARAMS["stop_decel_mps2"], rel=1e-3)


def test_the_plateau_is_reached_exactly_at_its_start_after_an_eased_braking():
    path = corner()
    profile = SpeedProfile(path, CFG, PARAMS)
    (a, b), = profile.turns
    start, end = plateau_span(path.s[a], path.s[b], path.s[-1], PARAMS)
    v, s = profile.static, path.s
    held = (s >= start + 0.1) & (s < end - 0.1)
    assert np.allclose(v[held], PLATEAU)
    accel, _ = accel_and_jerk(path, v)
    before = (s > start - 30) & (s < start - 12)          # the braking at its fitted rate
    assert np.median(accel[before]) == pytest.approx(-PARAMS["brake_mps2"], rel=0.02)
    easing = (s > start - 4) & (s < start - 0.2)          # and easing off before the plateau
    assert np.all(np.diff(accel[easing]) >= -1e-9)
    approach = (s > start - 40) & (s < start)
    assert v[approach].min() >= PLATEAU - 1e-9            # never dipping under the plateau


def test_the_rise_out_of_a_turn_starts_at_the_corner_at_the_rise_jerk():
    path = corner()
    profile = SpeedProfile(path, CFG, PARAMS)
    (a, b), = profile.turns
    _, end = plateau_span(path.s[a], path.s[b], path.s[-1], PARAMS)
    v, s = profile.static, path.s
    accel, jerk = accel_and_jerk(path, v)
    assert np.allclose(v[(s > end - 5) & (s < end - 0.1)], PLATEAU)    # still on the plateau
    rising = (s > end + 0.05) & (s < end + 0.2)
    assert np.all((accel[rising] > 0) & (accel[rising] < PARAMS["launch_mps2"]))
    past_kink = (s > end + 0.25) & (s < end + 0.45)       # the finite difference overshoots at it
    assert np.abs(jerk[past_kink]).max() <= 1.1 * JERK
    t_up = PARAMS["launch_mps2"] / JERK
    built = PLATEAU * t_up + PARAMS["launch_mps2"] * t_up ** 2 / 6     # the onset's distance
    after = (s > end + built + 0.5) & (s < end + built + 2.5)
    assert accel[after] == pytest.approx(PARAMS["launch_mps2"], rel=1e-3)


def test_the_mpc_reference_moves_off_at_once_from_rest():
    """The profile starts at 0; followed in time it launches at the launch rate."""
    path = straight()
    v = SpeedProfile(path, CFG, PARAMS).static
    ref = follow_profile(path.s, v, 0.0, np.full(10, 0.2))
    assert ref[0] > 0.0
    assert ref[-1] == pytest.approx(PARAMS["launch_mps2"] * 2.0, rel=0.05)


def test_with_the_rise_rule_the_reference_builds_up_its_acceleration_in_time():
    """From rest, the acceleration rises at the launch jerk to the launch rate (in time, which
    the profile in s cannot hold); after a cap it rises from the shuttle's own speed, not
    jumping back to the profile."""
    path = straight()
    v = SpeedProfile(path, CFG, PARAMS).static
    rate, jerk = PARAMS["launch_mps2"], JERK
    steps = np.full(10, 0.2)
    ref = follow_profile(path.s, v, 0.0, steps, rise=(rate, jerk))
    t_up = rate / jerk
    assert ref[-1] == pytest.approx(rate * (2.0 - t_up / 2), rel=0.05)
    assert ref[0] < 0.5 * rate * 0.2          # a ramp (in 0.05 s substeps), not a step
    # held below the profile at cruise (as by a cap), at rest acceleration: a smooth rise
    on = follow_profile(path.s, v, 30.0, steps, rise=(rate, jerk), v0=2.0, a0=0.0)
    assert on[0] < 2.0 + rate * 0.2 and np.all(np.diff(on) > 0)
    assert np.all(np.diff(np.r_[2.0, on]) <= rate * 0.2 + 1e-9)


@pytest.mark.skipif(not os.path.exists(os.path.join("cache", "map.pkl")),
                    reason="map cache not built")
def test_the_junction_1099_turn_is_found_on_a_planned_path():
    from common.scenario import Pose
    from shuttle_sim.config import SimConfig
    from shuttle_sim.planning.path.path_builder import build_path
    from shuttle_sim.planning.route.lane_graph import build_lane_graph
    from shuttle_sim.planning.route.search import plan_route
    from shuttle_sim.planning.route.snap import snap
    from shuttle_sim.world.map import load_map
    cfg, graph = SimConfig(), build_lane_graph(load_map())
    start, goal = Pose(763.0, 1720.0, -math.pi / 2), Pose(800.0, 1665.1, 0.0)
    route = plan_route(graph, snap(graph, start, cfg.route)[0], snap(graph, goal, cfg.route))
    path = build_path(graph, route, start, goal, cfg.path, cfg.smoothing,
                      load_params("vehicle"), load_params("path"))
    profile = SpeedProfile(path, CFG, PARAMS)
    assert len(profile.turns) == 1
    a, b = profile.turns[0]
    assert path.y[a] == pytest.approx(1685.0, abs=3.0)      # the recorded turn start
    peak = float(np.abs(path.curvature[a:b + 1]).max())
    assert peak == pytest.approx(PARAMS["turn_line"]["kappa"], abs=0.002)
    assert profile.static[(path.s > path.s[a] + 2) & (path.s < path.s[b] - 6)].max() == \
        pytest.approx(plateau_kmh(PARAMS, peak) / 3.6, abs=1e-6)


def test_a_turn_needs_its_heading_to_turn():
    """A short kink as sharp as a gentle turn but turning the heading little is no turn."""
    kink = PARAMS["turn_kappa"] * 1.2
    turned = math.radians(PARAMS["turn_heading_deg"]) * 0.5
    path = path_from_pieces([(100.0, 0.0), (turned / kink, kink), (100.0, 0.0)])
    assert SpeedProfile(path, CFG, PARAMS).turns == []
    turned = math.radians(PARAMS["turn_heading_deg"]) * 1.5
    path = path_from_pieces([(100.0, 0.0), (turned / kink, kink), (100.0, 0.0)])
    profile = SpeedProfile(path, CFG, PARAMS)
    assert len(profile.turns) == 1
    assert profile.turn_kmh[0] == pytest.approx(plateau_kmh(PARAMS, kink), abs=0.05)
