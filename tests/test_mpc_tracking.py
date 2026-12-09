"""The MPC drives the vehicle model along the synthetic paths: on the path, at the speed the
profile allows (cruise on a straight, slower through turns), to a stop at the end, within the
comfort and steering limits."""
import math

import numpy as np
import pytest

from figures.appendix.mpc_horizon.study import drive
from shuttle_sim.planning.path.synthetic import PATHS
from common.params import load_params
from shuttle_sim.config import SimConfig

CFG = SimConfig()


@pytest.fixture(scope="module", params=sorted(PATHS))
def run(request):
    return drive(PATHS[request.param]())


def test_reaches_the_end_and_stops(run):
    assert run.reached_end
    assert run.solver_failures == 0


def test_stays_on_the_path(run):
    assert np.max(np.abs(run.lateral_error_m)) < 0.3


def test_reaches_cruise_on_a_straight_and_keeps_to_the_limit():
    straight_run = drive(PATHS["straight"]())
    top = max(s.speed for s in straight_run.states)
    assert top == pytest.approx(load_params("speed_profile")["cruise_kmh"] / 3.6, abs=0.1)


def test_keeps_to_the_speed_limit(run):
    speed = np.array([s.speed for s in run.states])
    assert np.all(speed <= run.speed_limit_mps + 0.15)


def test_respects_comfort_and_steering_limits(run):
    mpc = load_params("mpc")
    dt = 1.0 / CFG.rates.control_hz
    accel = np.array([c.accel for c in run.commands])[::4]   # one per control update
    assert np.max(np.abs(np.diff(accel))) <= mpc["max_jerk_mps3"] * dt + 1e-6
    steer = np.array([c.steer for c in run.commands])
    assert np.max(np.abs(steer)) <= math.radians(load_params("vehicle")["max_steer_deg"]) + 1e-9
