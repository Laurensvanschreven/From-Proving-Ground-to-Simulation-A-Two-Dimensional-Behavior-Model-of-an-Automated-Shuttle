"""Open-loop replay: a module runs on the recorded drive, other road users one perception delay
late; its output is scored against the recording and never fed back into the motion."""
import math
from dataclasses import dataclass

import numpy as np

from common.params import load_params
from common.scenario import Scenario
from shuttle_sim.config import SimConfig
from shuttle_sim.messages import AgentState, VehicleState
from shuttle_sim.world.agents import ReplayedAgents
from shuttle_sim.world.scenario import load_scenario, split_of, usable

PERIOD_S = 1.0 / SimConfig().rates.control_hz
STRAIGHT_BELOW_MPS = 1.0    # curvature from the yaw rate above this speed


@dataclass
class Frame:
    state: VehicleState         # recorded shuttle at the reference point
    curvature: float
    seen: list[AgentState]      # other road users, one delay late


@dataclass
class Replay:
    scenario: Scenario
    frames: list[Frame]


def replay(name: str, delay_s: float | None = None) -> Replay:
    """The recorded drive every control period."""
    delay_s = load_params("perception")["delay_s"] if delay_s is None else delay_s
    behind = load_params("vehicle")["no_slip_behind_gps_m"]
    sc = load_scenario(name, split_of(name))
    ego, agents = sc.recorded_ego, ReplayedAgents(sc.agents)
    yaw = np.unwrap(ego.yaw)
    rate = ego.yaw_rate if ego.yaw_rate is not None else np.gradient(yaw, ego.t)
    frames = []
    for t in np.arange(ego.t[0] + delay_s, ego.t[-1], PERIOD_S):
        x, y, h, v, r = (float(np.interp(t, ego.t, q)) for q in (ego.x, ego.y, yaw, ego.speed, rate))
        state = VehicleState(t, x - behind * math.cos(h), y - behind * math.sin(h), h, v, 0.0)
        kappa = r / v if v > STRAIGHT_BELOW_MPS else 0.0
        frames.append(Frame(state, kappa, agents.at(t - delay_s)))
    return Replay(sc, frames)


def calibration_runs(with_others: bool = True) -> list[str]:
    """The calibration runs; with `with_others`, only those with another road user."""
    names = usable("calibration")
    if not with_others:
        return names
    return [n for n in names if load_scenario(n, split_of(n)).agents]
