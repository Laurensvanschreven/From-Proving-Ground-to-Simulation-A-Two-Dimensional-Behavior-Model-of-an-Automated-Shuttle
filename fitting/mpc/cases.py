"""Cases the MPC weights are fitted on: each calibration run's planned path and speed profile,
driven from rest with measurement noise; and recovery cases started beside the path or turned
away from it."""
import math
import warnings
from dataclasses import dataclass

import numpy as np

from common.params import load_params
from common.scenario import Pose
from fitting.speed_profile.fit import planned_path
from shuttle_sim.config import SimConfig
from shuttle_sim.control.mpc import Mpc, follow_profile
from shuttle_sim.planning.speed_profile import SpeedProfile
from shuttle_sim.messages import Command, Path, VehicleState
from shuttle_sim.planning.path.progress import PathProgress
from shuttle_sim.vehicle.bicycle import Vehicle
from shuttle_sim.world.scenario import load_scenario, split_of, usable

NOISE = {"position_m": 0.02, "yaw_rad": math.radians(0.1), "speed_mps": 0.05 / 3.6}
AFTER_REFERENCE_S = 20.0        # a run ends once stopped after the reference has, or this long
STOPPED_MPS = 0.01              # after it
RECOVERY_STARTS = ((0.0, 15.0), (0.5, 0.0), (0.5, 15.0))   # (beside [m], turned away [deg])
RECOVERY_S = 10.0
STRAIGHT_KAPPA, STRAIGHT_M = 0.01, 30.0   # a recovery starts where the path stays this straight


@dataclass
class Case:
    name: str
    path: Path
    profile: np.ndarray          # the speed profile on the path [m/s]
    start: VehicleState


def cases(graph, split: str = "calibration", cfg: SimConfig | None = None) -> list[Case]:
    cfg = cfg or SimConfig()
    params = load_params("speed_profile")
    out = []
    for name in usable(split):
        scenario = load_scenario(name, split_of(name))
        path = planned_path(scenario, cfg, graph)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            profile = SpeedProfile(path, cfg.speed_profile, params, v_start=0.0).static
        p = scenario.start
        out.append(Case(name, path, profile, VehicleState(0.0, p.x, p.y, p.yaw, 0.0, 0.0)))
    return out


def recovery_cases(drives: list[Case]) -> list[Case]:
    """Per drive one recovery case, the starts in RECOVERY_STARTS taken in turn; drives without a
    straight stretch at top speed are left out."""
    out = []
    for case in drives:
        path, v = case.path, case.profile
        top = np.flatnonzero(v >= 0.95 * v.max())
        for i in top:
            ahead = (path.s >= path.s[i]) & (path.s <= path.s[i] + STRAIGHT_M)
            if path.s[-1] - path.s[i] > STRAIGHT_M and np.all(
                    np.abs(path.curvature[ahead]) < STRAIGHT_KAPPA):
                break
        else:
            continue
        beside, away = RECOVERY_STARTS[len(out) % len(RECOVERY_STARTS)]
        yaw = path.yaw[i]
        start = VehicleState(0.0, path.x[i] - beside * math.sin(yaw),
                             path.y[i] + beside * math.cos(yaw),
                             yaw + math.radians(away), float(v[i]), 0.0)
        out.append(Case(f"{case.name} recovery {beside:g} m {away:g} deg", path, v, start))
    return out


def reference(case: Case, period_s: float, n: int) -> np.ndarray:
    """The speed asked for at the control updates 1..n: the profile followed from rest."""
    profile = load_params("speed_profile")
    rise = (profile["launch_mps2"], profile["jerk_mps3"])
    return follow_profile(case.path.s, case.profile, 0.0, np.full(n, period_s), rise=rise)


def simulate(case: Case, mpc_params: dict, noise: bool = True,
             seed: int = 0, cfg: SimConfig | None = None,
             duration_s: float | None = None) -> dict[str, np.ndarray]:
    """The MPC and the vehicle model on the case from its start, until stopped once the
    reference has (or for `duration_s`). Per control update: time, the true state, the distance
    along the path and the command."""
    cfg = cfg or SimConfig()
    vehicle_params = load_params("vehicle")
    profile = load_params("speed_profile")
    period = 1.0 / cfg.rates.control_hz
    dt = 1.0 / cfg.rates.physics_hz
    per_update = round(cfg.rates.physics_hz / cfg.rates.control_hz)
    rng = np.random.default_rng(seed)
    mpc = Mpc(case.path, cfg.mpc, cfg.path, mpc_params, vehicle_params, period,
              rise=(profile["launch_mps2"], profile["jerk_mps3"]))
    s0 = case.start
    vehicle = Vehicle(Pose(s0.x, s0.y, s0.yaw), vehicle_params, speed=s0.speed)
    progress = PathProgress(case.path, cfg.path)
    progress.place(s0.x, s0.y, s0.yaw)
    t_stop = (len(reference_until_stop(case, period)) * period if duration_s is None
              else duration_s)
    mpc.set_applied(Command(0.0, 0.0))
    out = {k: [] for k in ("t", "x", "y", "yaw", "speed", "s", "accel", "steer")}
    step = 0
    while True:
        st = vehicle.state
        if step % per_update == 0:
            seen = _noisy(st, rng) if noise else st
            progress.update(seen.x, seen.y, max_travel_m=seen.speed * period + 0.5)
            command = mpc.solve(seen, progress.index, case.profile).command
            mpc.set_applied(command)
            for k, v in (("t", st.t), ("x", st.x), ("y", st.y), ("yaw", st.yaw),
                         ("speed", st.speed), ("s", progress.s), ("accel", command.accel),
                         ("steer", command.steer)):
                out[k].append(v)
        vehicle.apply(command, dt)
        step += 1
        st = vehicle.state
        if duration_s is not None:
            if st.t >= duration_s:
                break
        elif (st.t >= t_stop and st.speed < STOPPED_MPS) or st.t > t_stop + AFTER_REFERENCE_S:
            break
    return {k: np.array(v) for k, v in out.items()}


def reference_until_stop(case: Case, period_s: float, max_s: float = 600.0) -> np.ndarray:
    """The reference until it has stopped at the end of the path."""
    v = reference(case, period_s, int(max_s / period_s))
    moving = np.flatnonzero(v > 1e-3)
    return v[:moving[-1] + 2] if len(moving) else v[:1]


def _noisy(st: VehicleState, rng: np.random.Generator) -> VehicleState:
    n = rng.standard_normal(4)
    return VehicleState(st.t, st.x + NOISE["position_m"] * n[0], st.y + NOISE["position_m"] * n[1],
                        st.yaw + NOISE["yaw_rad"] * n[2],
                        max(st.speed + NOISE["speed_mps"] * n[3], 0.0), st.steer)
