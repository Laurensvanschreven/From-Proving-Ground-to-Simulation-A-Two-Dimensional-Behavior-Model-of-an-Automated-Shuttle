"""The vehicle model moves as the kinematic bicycle model says, independent of the step size."""
import math

import numpy as np
import pytest

from common.scenario import (Pose, Track, body_centers, center_ahead_of_reference_m,
                             no_slip_point)
from shuttle_sim.messages import Command
from shuttle_sim.vehicle.bicycle import Vehicle

PARAMS = {"wheelbase_m": 2.8, "max_steer_deg": 30.0}


def drive(command: Command, duration_s: float, dt: float, speed: float = 0.0) -> Vehicle:
    vehicle = Vehicle(Pose(0.0, 0.0, 0.0), PARAMS, speed=speed)
    for _ in range(round(duration_s / dt)):
        vehicle.apply(command, dt)
    return vehicle


def test_straight_line_with_constant_acceleration():
    state = drive(Command(accel=0.5, steer=0.0), duration_s=4.0, dt=0.05).state
    assert state.x == pytest.approx(0.5 * 0.5 * 4.0 ** 2)
    assert state.y == pytest.approx(0.0)
    assert state.speed == pytest.approx(2.0)


def test_full_circle_returns_to_start():
    steer = math.radians(20.0)
    radius = PARAMS["wheelbase_m"] / math.tan(steer)
    speed = 3.0
    lap_s = 2.0 * math.pi * radius / speed
    state = drive(Command(accel=0.0, steer=steer), duration_s=lap_s, dt=lap_s / 400,
                  speed=speed).state
    assert state.x == pytest.approx(0.0, abs=1e-9)
    assert state.y == pytest.approx(0.0, abs=1e-9)
    assert state.yaw == pytest.approx(2.0 * math.pi)


def test_step_size_does_not_change_the_motion():
    command = Command(accel=0.3, steer=math.radians(15.0))
    fine = drive(command, duration_s=0.2, dt=0.05, speed=4.0).state
    coarse = drive(command, duration_s=0.2, dt=0.2, speed=4.0).state
    for field in ("x", "y", "yaw", "speed"):
        assert getattr(fine, field) == pytest.approx(getattr(coarse, field))


def test_braking_stops_at_zero_speed():
    state = drive(Command(accel=-5.0, steer=0.0), duration_s=1.0, dt=0.05, speed=2.0).state
    assert state.speed == 0.0
    assert state.x == pytest.approx(2.0 ** 2 / (2 * 5.0))


def test_steering_is_clamped_to_the_limit():
    vehicle = Vehicle(Pose(0.0, 0.0, 0.0), PARAMS, speed=1.0)
    state = vehicle.apply(Command(accel=0.0, steer=math.radians(45.0)), 0.05)
    assert state.steer == pytest.approx(math.radians(30.0))


def test_the_body_sits_where_the_gps_offset_puts_it():
    """With the GPS point g ahead of the body center and the no-slip point d behind the GPS point,
    the reference point is d behind the recorded pose, and the body center g behind it."""
    vehicle = {"no_slip_behind_gps_m": 0.8, "gps_ahead_of_center_m": 0.3}
    gps = Pose(10.0, 5.0, math.pi / 2)
    ref = no_slip_point(gps, vehicle["no_slip_behind_gps_m"])
    assert (ref.x, ref.y) == pytest.approx((10.0, 4.2))
    ahead = center_ahead_of_reference_m(vehicle)
    center = (ref.x + ahead * math.cos(ref.yaw), ref.y + ahead * math.sin(ref.yaw))
    one = np.array([0.0])
    track = Track(one, one + 10.0, one + 5.0, one + math.pi / 2, one)
    recorded = body_centers(track, vehicle["gps_ahead_of_center_m"])
    assert center == pytest.approx((recorded.x[0], recorded.y[0]))
    assert center == pytest.approx((10.0, 4.7))
