"""Everything present during a run: map, scenario, replayed road users and the start
(at the launch, or rolling from a recording time)."""
import math
from dataclasses import dataclass

import numpy as np

from common.map_format import CityMap
from common.params import load_params
from common.scenario import Pose, Scenario, center_ahead_of_reference_m, no_slip_point
from shuttle_sim.config import SimConfig
from shuttle_sim.messages import Command, VehicleState
from shuttle_sim.world.agents import ReplayedAgents
from shuttle_sim.world.map import load_map
from shuttle_sim.world.scenario import load_scenario

GOAL_M = 2.0                # goal reached within this distance
STOPPED_MPS = 0.2           # and below this speed
SLOPE_S = 0.25              # start acceleration and yaw rate over this either side
STEER_FROM_MPS = 0.5        # start steering from the yaw rate above this speed
WARM_UP_S = 10.0            # recorded drive followed before a rolling start
MOVING_AT_START_MPS = 0.3   # a recording this fast at its first moment starts rolling


@dataclass
class World:
    city_map: CityMap
    scenario: Scenario
    agents: ReplayedAgents
    start: Pose             # reference point
    start_speed: float
    start_t: float          # the recording's time at simulation time 0
    start_accel: float = 0.0
    start_steer: float = 0.0  # rad

    def goal_reached(self, state: VehicleState) -> bool:
        """True once the shuttle stands within GOAL_M of the scenario goal."""
        goal = self.scenario.goal
        return (math.hypot(state.x - goal.x, state.y - goal.y) < GOAL_M
                and state.speed < STOPPED_MPS)


def load_world(scenario_name: str, cfg: SimConfig, split: str = "calibration",
               start_t: float | None = None) -> World:
    scenario = load_scenario(scenario_name, split)
    start, speed, t0, accel, steer = scenario.start, 0.0, 0.0, 0.0, 0.0
    if start_t is not None:
        ego = scenario.recorded_ego
        t0 = float(np.clip(start_t, ego.t[0], ego.t[-1]))
        center = Pose(*(float(np.interp(t0, ego.t, q)) for q in (ego.x, ego.y, np.unwrap(ego.yaw))))
        start = no_slip_point(center, load_params("vehicle")["no_slip_behind_gps_m"])
        speed = float(np.interp(t0, ego.t, ego.speed))
        accel, steer = start_commands(ego, t0, load_params("vehicle")["wheelbase_m"])
    return World(load_map(), scenario, ReplayedAgents(scenario.agents, t0), start, speed, t0,
                 accel, steer)


def recorded_drive(world: World, period_s: float) -> list[tuple[VehicleState, Command]]:
    """The recorded drive over WARM_UP_S before a rolling start: states and commands."""
    if world.start_t <= 0.0:
        return []
    ego, vehicle = world.scenario.recorded_ego, load_params("vehicle")
    yaw = np.unwrap(ego.yaw)
    out = []
    for t in np.arange(max(world.start_t - WARM_UP_S, ego.t[0]), world.start_t - 1e-9, period_s):
        center = Pose(float(np.interp(t, ego.t, ego.x)), float(np.interp(t, ego.t, ego.y)),
                      float(np.interp(t, ego.t, yaw)))
        ref = no_slip_point(center, vehicle["no_slip_behind_gps_m"])
        accel, steer = start_commands(ego, t, vehicle["wheelbase_m"])
        out.append((VehicleState(t=float(t - world.start_t), x=ref.x, y=ref.y, yaw=ref.yaw,
                                 speed=float(np.interp(t, ego.t, ego.speed)), steer=steer),
                    Command(accel, steer)))
    return out


def start_commands(ego, t0: float, wheelbase_m: float) -> tuple[float, float]:
    """Recorded acceleration and steering angle at t0, from the slopes of speed and heading."""
    a, b = t0 - SLOPE_S, t0 + SLOPE_S
    accel = float(np.interp(b, ego.t, ego.speed) - np.interp(a, ego.t, ego.speed)) / (b - a)
    speed = float(np.interp(t0, ego.t, ego.speed))
    if speed < STEER_FROM_MPS:
        return accel, 0.0
    yaw = np.unwrap(ego.yaw)
    rate = float(np.interp(b, ego.t, yaw) - np.interp(a, ego.t, yaw)) / (b - a)
    return accel, math.atan(wheelbase_m * rate / speed)


def _box(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    half = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * (length / 2, width / 2)
    return half @ np.array([[c, s], [-s, c]]) + (x, y)


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two rectangles (4 x 2 corners) overlap (separating axes)."""
    for box in (a, b):
        for i in (0, 1):
            edge = box[i + 1] - box[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def collision(state: VehicleState, agents, vehicle_params: dict) -> str | None:
    """The id of a road user the shuttle's body overlaps (its pose is the reference point), or
    None."""
    ahead = center_ahead_of_reference_m(vehicle_params)
    own = _box(state.x + ahead * math.cos(state.yaw), state.y + ahead * math.sin(state.yaw),
               state.yaw, vehicle_params["length_m"], vehicle_params["width_m"])
    for a in agents:
        if _overlap(own, _box(a.pose.x, a.pose.y, a.pose.yaw, a.length_m, a.width_m)):
            return a.agent_id
    return None
