"""Interaction modules compute what their formulas say."""
import math

import numpy as np
import pytest

from shuttle_sim.planning.path.synthetic import path_from_pieces
from common.params import load_params
from common.scenario import Pose, center_ahead_of_reference_m
from shuttle_sim.config import SimConfig
from shuttle_sim.control.controller import Controller
from shuttle_sim.control.following import Following
from shuttle_sim.control.junction_check import Gate, JunctionCheck, distance_to_conflict
from shuttle_sim.control.outer_area import OuterArea
from shuttle_sim.control.safety_corridor import SafetyCorridor
from shuttle_sim.messages import AgentState, Command, ConflictLane, JunctionApproach, VehicleState
from shuttle_sim.simulation import load_all

VEHICLE = load_params("vehicle")
HALF_W = VEHICLE["width_m"] / 2
LENGTH = VEHICLE["length_m"]
FRONT_M = center_ahead_of_reference_m(VEHICLE) + LENGTH / 2
CAR = (5.15, 1.90)
PATH = path_from_pieces([(120.0, 0.0)])
CORRIDOR = dict(beside_m=0.25, reach_m=0.5, headway_s=1.0, stopping_decel_mps2=5.0,
                decel_mps2=4.8, jerk_mps3=10.0, stopped_mps=0.2)
OUTER = dict(beside_m=1.0, behind_m=1.0, reach_m=2.0, headway_s=2.0, decel_mps2=1.4,
             onset_jerk_mps3=1.7, release_jerk_mps3=1.0)
GATE = dict(up_m=12.0, down_m=5.0, check_from_m=10.0, commit_m=7.5, wait_s=1.0, delay_s=0.5,
            stop_gap_m=1.9)
FOLLOW = dict(lane_half_m=1.75, range_m=60.0, same_way_deg=45.0, min_gap_m=1.8, decel_mps2=0.3,
              hold_gain_per_s=0.06, hold_gap_m=1.2, hold_lead_share=0.4)


def shuttle(t=0.0, x=0.0, speed=5.0) -> VehicleState:
    return VehicleState(t=t, x=x, y=0.0, yaw=0.0, speed=speed, steer=0.0)


def car(ahead_m: float, beside_m: float, agent_id: str = "car", yaw: float = 0.0,
        speed: float = 0.0) -> AgentState:
    """Rear `ahead_m` past the front bumper, near side `beside_m` beyond the shuttle's left side."""
    return AgentState(agent_id, "vehicle", *CAR,
                      Pose(FRONT_M + ahead_m + CAR[0] / 2, HALF_W + beside_m + CAR[1] / 2, yaw),
                      speed)


def in_path(ahead_m: float, **kw) -> AgentState:
    return car(ahead_m, -HALF_W - CAR[1] / 2, **kw)


# safety corridor

def test_corridor_reaches_the_stopping_distance():
    corridor = SafetyCorridor(CORRIDOR, HALF_W, LENGTH, FRONT_M)
    v = 5.0
    reach = 0.5 + 1.0 * v + v ** 2 / (2 * 5.0)
    assert corridor.occupied(shuttle(speed=v), 0.0, [in_path(reach - 0.1)])
    assert not corridor.occupied(shuttle(speed=v), 0.0, [in_path(reach + 0.1)])
    assert corridor.occupied(shuttle(speed=v), 0.0, [car(-3.0, 0.2)])         # alongside
    assert not corridor.occupied(shuttle(speed=v), 0.0, [car(-3.0, 0.3)])


def test_corridor_follows_the_arc():
    corridor = SafetyCorridor(CORRIDOR, HALF_W, LENGTH, FRONT_M)
    r, state = 10.0, shuttle(speed=5.0)
    ang = (FRONT_M + 5.0 + CAR[0] / 2) / r
    on_arc = AgentState("car", "vehicle", *CAR, Pose(r * math.sin(ang), r * (1 - math.cos(ang)),
                                                      ang), 0.0)
    ahead = in_path(5.0)
    assert corridor.occupied(state, 1 / r, [on_arc])
    assert not corridor.occupied(state, 1 / r, [ahead])
    assert corridor.occupied(state, 0.0, [ahead])


def test_emergency_brake_ramps_to_its_deceleration_and_stays_stopped():
    corridor = SafetyCorridor(CORRIDOR, HALF_W, LENGTH, FRONT_M)
    mpc = Command(accel=0.3, steer=0.01)
    accels = [corridor.apply(mpc, shuttle(t=0.2 * k, speed=4.0), True)[0].accel
              for k in range(10)]
    assert min(accels) == pytest.approx(-CORRIDOR["decel_mps2"])
    assert np.diff(accels).min() >= -CORRIDOR["jerk_mps3"] * 0.2 - 1e-9
    corridor.apply(mpc, shuttle(t=2.0, speed=0.0), False)
    command, active = corridor.apply(mpc, shuttle(t=9.0, speed=0.0), False)
    assert corridor.stopped and active and command.accel < 0.0


# outer area

def test_outer_area_extent_and_leader_left_out():
    outer = OuterArea(PATH, OUTER, HALF_W, FRONT_M)
    assert outer.occupied(shuttle(), 0.0, [car(4.0, 0.9)], None)
    assert not outer.occupied(shuttle(), 0.0, [car(4.0, 1.1)], None)
    assert outer.occupied(shuttle(), 0.0, [car(-CAR[0] - 0.9, 0.5)], None)     # 0.9 m behind front
    assert not outer.occupied(shuttle(), 0.0, [car(-CAR[0] - 1.1, 0.5)], None)
    assert not outer.occupied(shuttle(), 0.0, [car(4.0, 0.5, agent_id="lead")], "lead")


def test_slowdown_stays_within_its_deceleration_and_jerks():
    outer = OuterArea(PATH, OUTER, HALF_W, FRONT_M)
    cap = outer.update(shuttle(speed=5.0), 0.0, 0.0, True)
    assert cap[0] == pytest.approx(5.0) and cap[-1] == pytest.approx(0.0, abs=0.01)
    t = np.r_[0.0, np.cumsum(np.diff(PATH.s) / np.maximum(0.5 * (cap[1:] + cap[:-1]), 0.1))]
    a = np.gradient(cap, t)
    assert a.min() >= -OUTER["decel_mps2"] - 0.02
    moving = cap > 0.05
    assert np.gradient(a, t)[moving].min() >= -OUTER["onset_jerk_mps3"] - 0.2


def test_slowdown_is_lifted_after_its_release():
    outer = OuterArea(PATH, OUTER, HALF_W, FRONT_M)
    outer.update(shuttle(speed=5.0), 0.0, 0.0, True)
    outer.update(shuttle(t=1.0, speed=3.0), -1.0, 5.0, False)
    release_s = 1.0 / OUTER["release_jerk_mps3"]
    assert outer.update(shuttle(t=1.0 + release_s + 0.01, speed=3.0), 0.0, 8.0, False) is None


# junction check

LANE = ConflictLane(centerline=np.array([[60.0, -40.0], [60.0, 40.0]]), s_conflict_m=40.0,
                    half_width_m=1.75)
APPROACH = JunctionApproach(stop_line_s_m=55.0, lanes=(LANE,))


def crossing(d_m: float, heading=math.pi / 2) -> AgentState:
    return AgentState("car", "vehicle", *CAR, Pose(60.0, -d_m, heading), 3.0)


def test_distance_to_conflict_along_the_lane():
    assert distance_to_conflict(LANE, crossing(8.0)) == pytest.approx(8.0)
    assert distance_to_conflict(LANE, crossing(8.0, heading=-math.pi / 2)) is None


def test_gate_yields_after_its_delay_and_goes_after_its_wait():
    gate = Gate(APPROACH, GATE, 0.0)
    front = APPROACH.stop_line_s_m - 8.0
    decided = [gate.update(0.1 * k, front, [crossing(5.0)], 0.0) for k in range(20)]
    assert decided.index(True) * 0.1 == pytest.approx(GATE["delay_s"], abs=1e-6)
    t0 = 2.0
    after = [gate.update(t0 + 0.1 * k, front, [], 0.0) for k in range(60)]
    assert after.index(False) * 0.1 == pytest.approx(GATE["wait_s"] + GATE["delay_s"], abs=0.11)


def test_gate_goes_past_the_commit_point_or_with_the_zone_clear():
    clear = Gate(APPROACH, GATE, 0.0)
    assert not any(clear.update(0.1 * k, APPROACH.stop_line_s_m - 8.0, [crossing(15.0)], 5.0)
                   for k in range(20))
    committed = Gate(APPROACH, GATE, 0.0)
    assert not any(committed.update(0.1 * k, APPROACH.stop_line_s_m - 7.0, [crossing(5.0)], 5.0)
                   for k in range(20))


def test_junction_stop_ends_its_gap_before_the_line():
    stop = (0.74, 0.54, 0.39)
    check = JunctionCheck(PATH, (APPROACH,), GATE | {"delay_s": 0.0}, stop, FRONT_M, 0.0)
    front = APPROACH.stop_line_s_m - 9.0 - FRONT_M      # within the check, before the commit
    cap = check.update(shuttle(speed=2.2), 0.0, front, [crossing(5.0)])
    stop_s = APPROACH.stop_line_s_m - GATE["stop_gap_m"] - FRONT_M
    assert cap[PATH.s >= stop_s + 0.05].max() == 0.0
    braking = np.isfinite(cap) & (cap > 0.05)
    t = np.r_[0.0, np.cumsum(np.diff(PATH.s[braking]) / (0.5 * (cap[braking][1:]
                                                               + cap[braking][:-1])))]
    assert np.gradient(cap[braking], t).min() >= -stop[0] - 0.02


# car following

def test_leader_is_ahead_in_lane_driving_the_same_way():
    f = Following(PATH, FOLLOW, FRONT_M)
    assert f.leader(0.0, [in_path(20.0, agent_id="lead")])[1] == pytest.approx(20.0, abs=0.1)
    assert f.leader(0.0, [car(20.0, 2.0)]) is None                        # next lane
    assert f.leader(0.0, [in_path(20.0, yaw=math.pi)]) is None            # oncoming
    assert f.leader(0.0, [in_path(-8.0)]) is None                         # behind
    near = f.leader(0.0, [in_path(30.0, agent_id="far"), in_path(15.0, agent_id="near")])
    assert near[0] == "near"


def test_following_cap_is_the_lower_of_safe_speed_and_spring():
    f = Following(PATH, FOLLOW, FRONT_M)
    near, leader = f.update(0.0, [in_path(2.5, agent_id="lead", speed=3.0)])
    far, _ = f.update(0.0, [in_path(40.0, agent_id="lead", speed=3.0)])
    assert leader == "lead"
    assert near[0] == pytest.approx(math.sqrt(2 * 0.3 * (2.5 - 1.8)), abs=0.02)        # edge
    assert far[0] == pytest.approx(0.06 * (40.0 - 1.2) + 0.4 * 3.0, abs=0.02)         # spring


# controller

def test_controller_sees_road_users_one_perception_delay_late():
    params = load_all()
    controller = Controller(PATH, SimConfig(), params)
    ahead = [in_path(3.0)]
    acted = [controller.step(shuttle(t=0.2 * k, speed=3.0), ahead).emergency for k in range(6)]
    delay = params["perception"]["delay_s"]
    assert acted.index(True) * 0.2 == pytest.approx(math.ceil(delay / 0.2 - 1e-9) * 0.2, abs=1e-6)
