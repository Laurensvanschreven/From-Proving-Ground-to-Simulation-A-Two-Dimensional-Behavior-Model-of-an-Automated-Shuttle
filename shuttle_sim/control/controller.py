"""Motion controller: the interaction modules cap the speed profile, the MPC tracks the lowest
cap, the safety corridor may override the MPC's acceleration.

Other road users reach every module one perception delay late."""
from dataclasses import dataclass

import numpy as np

from common.scenario import Pose, center_ahead_of_reference_m
from shuttle_sim.config import SimConfig
from shuttle_sim.control.following import Following
from shuttle_sim.control.junction_check import JunctionCheck
from shuttle_sim.control.mpc import Mpc
from shuttle_sim.control.outer_area import OuterArea
from shuttle_sim.control.safety_corridor import SafetyCorridor
from shuttle_sim.messages import (AgentState, Command, JunctionApproach, Path, SafetyCheck,
                                  VehicleState)
from shuttle_sim.module import Delayed, Module
from shuttle_sim.planning.path.progress import PathProgress
from shuttle_sim.planning.speed_profile import SpeedProfile

PROFILE, FOLLOWING, SLOWDOWN, JUNCTION = (
    "speed profile", "following", "slowdown (outer area)", "junction stop")


@dataclass(frozen=True)
class ControlOutput:
    command: Command
    speed_limit: float          # at the shuttle
    check: SafetyCheck
    leader: str | None
    yielding: bool
    emergency: bool             # the safety corridor replaced the MPC's acceleration
    stopped: bool               # stopped by an emergency brake
    asks: dict[str, float]      # each module's speed at the shuttle (inf: none)
    solver_ok: bool
    plan: np.ndarray            # (N + 1, 2) MPC's planned positions
    reference: tuple | None = None  # (stations, speeds) the MPC follows


class Controller(Module):
    def __init__(self, path: Path, cfg: SimConfig, params: dict[str, dict],
                 junctions: tuple[JunctionApproach, ...] = (), v_start: float = 0.0,
                 start: Pose | None = None, start_command: Command | None = None) -> None:
        """`start`, `start_command`: pose and command of a rolling start."""
        super().__init__(cfg.rates.control_hz)
        vehicle, profile = params["vehicle"], params["speed_profile"]
        front_m = center_ahead_of_reference_m(vehicle) + vehicle["length_m"] / 2
        half_w = vehicle["width_m"] / 2
        delay_s = params["perception"]["delay_s"]
        self._path = path
        self._front_m = front_m
        self._period_s = 1.0 / cfg.rates.control_hz
        self._steps_s = np.asarray(cfg.mpc.steps_s)
        self._off = set(cfg.off)
        self._sensor = Delayed(delay_s, initial=[])
        self._seen: list[AgentState] = []
        self._accel = 0.0

        self._progress = PathProgress(path, cfg.path)
        if start is not None:
            self._progress.place(start.x, start.y, start.yaw)
        self._profile = SpeedProfile(path, cfg.speed_profile, profile, v_start=v_start).static
        self._following = Following(path, params["following"], front_m)
        self._outer = OuterArea(path, params["outer_area"], half_w, front_m)
        self._junction = JunctionCheck(
            path, junctions, params["junction_check"],
            (profile["stop_decel_mps2"], profile["jerk_mps3"], profile["jerk_mps3"]),
            front_m, delay_s)
        self._corridor = SafetyCorridor(params["safety_corridor"], half_w, vehicle["length_m"],
                                        front_m)
        self._mpc = Mpc(path, cfg.mpc, cfg.path, params["mpc"], vehicle, self._period_s,
                        rise=(profile["launch_mps2"], profile["jerk_mps3"]),
                        recover_jerk=params["outer_area"]["release_jerk_mps3"])
        if start_command is not None:
            self._accel = start_command.accel
            self._mpc.continue_from(start_command)

    def continue_from(self, command: Command, start: Pose) -> None:
        """Start at `start` with `command` acting (a rolling start)."""
        self._progress.place(start.x, start.y, start.yaw)
        self._accel = command.accel
        self._mpc.continue_from(command)

    def warm_up(self, drive: list[tuple[VehicleState, Command]], agents_at) -> None:
        """Run along a recorded drive, applying its commands, so the modules' memory at a rolling
        start is the real shuttle's."""
        if not drive:
            return
        state = drive[0][0]
        self._progress.place(state.x, state.y, state.yaw)
        for state, command in drive:
            self.step(state, agents_at(state.t))
            self._mpc.set_applied(command)
            self._accel = command.accel

    def sense(self, t: float, agents: list[AgentState]) -> None:
        """Record the road users every physics step, so the delay is exact."""
        self._seen = self._sensor.update(t, agents)

    def step(self, state: VehicleState, agents: list[AgentState]) -> ControlOutput:
        self.sense(state.t, agents)
        agents = self._seen
        self._progress.update(state.x, state.y, max_travel_m=state.speed * self._period_s + 0.5)
        s, i = self._progress.s, self._progress.index
        kappa = float(self._path.curvature[i])
        none = np.full(len(self._path.s), np.inf)

        # interaction modules
        follow, leader = ((none, None) if "following" in self._off
                          else self._following.update(s, agents))
        outer = self._outer.occupied(state, kappa, agents, leader)
        corridor = self._corridor.occupied(state, kappa, agents)
        slowdown = self._outer.update(state, self._accel, s, outer and "slowdown" not in self._off)
        stop = (None if "junction" in self._off
                else self._junction.update(state, self._accel, s, agents))
        limit = self._profile
        for cap in (follow, slowdown, stop):
            if cap is not None:
                limit = np.minimum(limit, cap)

        # MPC, then the safety corridor
        solution = self._mpc.solve(state, i, limit)
        command, emergency = self._corridor.apply(solution.command, state,
                                                  corridor and "emergency" not in self._off)
        self._mpc.set_applied(command)
        self._accel = command.accel

        asks = {name: float(cap[i]) if cap is not None else np.inf
                for name, cap in ((PROFILE, self._profile), (FOLLOWING, follow),
                                  (SLOWDOWN, slowdown), (JUNCTION, stop))}
        return ControlOutput(command=command, speed_limit=float(limit[i]),
                             check=SafetyCheck(corridor=corridor, outer=outer), leader=leader,
                             yielding=stop is not None, emergency=emergency,
                             stopped=self._corridor.stopped, asks=asks,
                             solver_ok=solution.solved, plan=solution.planned_states[:, :2],
                             reference=self._reference(state, s, solution.speed_reference))

    def _reference(self, state: VehicleState, s_m: float, speeds) -> tuple | None:
        """The MPC's speed reference laid along the path."""
        if speeds is None:
            return None
        v = np.r_[state.speed, speeds]
        ds = np.cumsum((v[1:] + v[:-1]) / 2 * self._steps_s)
        return np.r_[s_m, s_m + ds], v
