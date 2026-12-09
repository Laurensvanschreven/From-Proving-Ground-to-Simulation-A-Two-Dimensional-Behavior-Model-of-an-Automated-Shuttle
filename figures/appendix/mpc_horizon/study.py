"""MPC horizon study: drive the MPC on synthetic paths and corners for a horizon grid."""
import math
from dataclasses import dataclass

import numpy as np

from common.params import load_params
from common.scenario import Pose

from shuttle_sim.config import SimConfig
from shuttle_sim.control.mpc import Mpc, MpcSolution
from shuttle_sim.messages import Command, Path, VehicleState
from shuttle_sim.planning.path.progress import PathProgress
from shuttle_sim.planning.path.synthetic import turn_90
from shuttle_sim.planning.speed_profile import SpeedProfile
from shuttle_sim.vehicle.bicycle import Vehicle


@dataclass
class Drive:
    states: list[VehicleState]     # every physics step
    commands: list[Command]        # every physics step (held between control updates)
    lateral_error_m: np.ndarray    # every physics step, signed, left of the path positive
    heading_error_rad: np.ndarray  # every physics step, shuttle heading minus path heading
    progress_m: np.ndarray         # every physics step, distance along the path
    speed_limit_mps: np.ndarray    # every physics step, the speed limit at the progress point
    solutions: list[MpcSolution]   # every control update
    reached_end: bool
    solver_failures: int


def lateral_error(path: Path, index: int, x: float, y: float) -> float:
    yaw = path.yaw[index]
    return -math.sin(yaw) * (x - path.x[index]) + math.cos(yaw) * (y - path.y[index])


def drive(path: Path, cfg: SimConfig = SimConfig(), max_time_s: float = 120.0,
          mpc_params: dict | None = None, lateral_offset_m: float = 0.0,
          heading_offset_deg: float = 0.0, start_speed_mps: float = 0.0,
          speed_params: dict | None = None, limit: np.ndarray | None = None) -> Drive:
    """`mpc_params` and `speed_params` replace params/mpc and params/speed_profile, e.g. for a
    sensitivity sweep; `limit` replaces the speed profile (m/s at every path point). The offsets start the shuttle beside the path (left positive) and turned
    away from it, to test recovery."""
    vehicle_params = load_params("vehicle")
    speed_params = speed_params or load_params("speed_profile")
    mpc = Mpc(path, cfg.mpc, cfg.path, mpc_params or load_params("mpc"), vehicle_params,
              1.0 / cfg.rates.control_hz)
    if limit is None:
        limit = SpeedProfile(path, cfg.speed_profile, speed_params, v_start=start_speed_mps).static
    progress = PathProgress(path, cfg.path)     # the controller's, updated at control rate
    measured = PathProgress(path, cfg.path)     # for the metrics, updated every physics step
    start = Pose(path.x[0] - lateral_offset_m * math.sin(path.yaw[0]),
                 path.y[0] + lateral_offset_m * math.cos(path.yaw[0]),
                 path.yaw[0] + math.radians(heading_offset_deg))
    vehicle = Vehicle(start, vehicle_params, speed=start_speed_mps)

    dt = 1.0 / cfg.rates.physics_hz
    steps_per_update = round(cfg.rates.physics_hz / cfg.rates.control_hz)
    states, commands, errors, headings, progress_m, limits, solutions = [], [], [], [], [], [], []
    command = Command(accel=0.0, steer=0.0)
    failures = 0
    reached_end = False
    for step in range(round(max_time_s / dt)):
        state = vehicle.state
        if step % steps_per_update == 0:
            progress.update(state.x, state.y,
                            max_travel_m=state.speed / cfg.rates.control_hz + 0.5)
            solution = mpc.solve(state, progress.index, limit)
            solutions.append(solution)
            failures += not solution.solved
            command = solution.command
            mpc.set_applied(command)
            if path.s[-1] - progress.s < 1.0 and state.speed < 0.05:
                reached_end = True
                break
        measured.update(state.x, state.y, max_travel_m=state.speed * dt + 0.1)
        states.append(state)
        commands.append(command)
        errors.append(lateral_error(path, measured.index, state.x, state.y))
        headings.append(state.yaw - path.yaw[measured.index])
        progress_m.append(measured.s)
        # speed limit at the shuttle, interpolated in v^2
        i = measured.index
        along = (state.x - path.x[i]) * math.cos(path.yaw[i]) + (state.y - path.y[i]) * math.sin(
            path.yaw[i])
        limits.append(math.sqrt(np.interp(path.s[i] + along, path.s, limit ** 2)))
        vehicle.apply(command, dt)
    return Drive(states, commands, np.array(errors), np.array(headings), np.array(progress_m),
                 np.array(limits), solutions, reached_end, failures)


END_MARGIN_M = 15.0


def uniform(n: int, step_s: float = 0.2) -> tuple[float, ...]:
    return (step_s,) * n


def _compute_ms(runs: list[Drive]) -> np.ndarray:
    return 1000.0 * np.array([s.compute_time_s for run in runs for s in run.solutions])


CORNER_LATERAL_ACCEL_MPS2 = 1.0


TRANSITION_M = 1.0          # map turns are mostly arcs, with hardly any easing in


MAX_TIME_S = 60.0


def min_turning_radius_m() -> float:
    vehicle = load_params("vehicle")
    return vehicle["wheelbase_m"] / math.tan(math.radians(vehicle["max_steer_deg"]))


def corner_speed_mps(radius_m: float) -> float:
    return math.sqrt(CORNER_LATERAL_ACCEL_MPS2 * radius_m)


def run_speed_mps(radius_m: float, slow: bool) -> float:
    """The speed the corner is driven at: the corner speed, or the normal cruise speed."""
    return corner_speed_mps(radius_m) if slow else load_params("speed_profile")["cruise_kmh"] / 3.6


def corner_run(radius_m: float, slow: bool, max_time_s: float = MAX_TIME_S,
               cfg: SimConfig = SimConfig()) -> Drive:
    # one fixed speed through the corner: the turn slowing of the speed profile switched off
    speed = load_params("speed_profile") | dict(cruise_kmh=3.6 * run_speed_mps(radius_m, slow),
                                                turn_kappa=math.inf)
    return drive(turn_90(radius_m, TRANSITION_M), cfg, max_time_s=max_time_s,
                 speed_params=speed)


STEPS_S = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6)


HORIZONS_S = (1.2, 2.0, 2.6, 4.0, 6.0, 8.0, 10.0)


MAX_STEPS = 60


WORKERS = 8


def cells() -> list[tuple[float, float, int]]:
    """(step size, horizon length, number of steps) of every grid in the sweep."""
    out = []
    for step in STEPS_S:
        for horizon in HORIZONS_S:
            n = round(horizon / step)
            if 3 <= n <= MAX_STEPS:
                out.append((step, horizon, n))
    return out
