"""Safety corridor: brake to a standstill when a road user enters it; stay stopped."""
import numpy as np

from shuttle_sim.control.areas import arc_frame, outline
from shuttle_sim.messages import AgentState, Command, VehicleState


class SafetyCorridor:
    def __init__(self, params: dict, half_width_m: float, length_m: float,
                 front_m: float) -> None:
        self._p = params
        self._half_w = half_width_m
        self._length = length_m
        self._front_m = front_m
        self._active = False
        self.stopped = False            # stopped by an emergency brake: needs the operator
        self._accel = 0.0
        self._t = None

    def occupied(self, state: VehicleState, curvature: float, agents: list[AgentState]) -> bool:
        """Any road user within beside_m of the shuttle's side, from its rear to its stopping
        distance ahead: reach_m + headway_s * v + v^2 / (2 stopping_decel_mps2)."""
        p, v = self._p, state.speed
        length = p["reach_m"] + p["headway_s"] * v + v ** 2 / (2 * p["stopping_decel_mps2"])
        for agent in agents:
            x, y = arc_frame(state, curvature, self._front_m, outline(agent))
            if ((np.abs(y) < self._half_w + p["beside_m"]) & (x >= -self._length)
                    & (x <= length)).any():
                return True
        return False

    def apply(self, command: Command, state: VehicleState,
              occupied: bool) -> tuple[Command, bool]:
        """The command to apply, and whether the emergency brake replaced the MPC's."""
        p = self._p
        dt = 0.0 if self._t is None else state.t - self._t
        self._t = state.t
        if occupied:
            self._active = True
        if self._active and state.speed <= p["stopped_mps"]:
            self.stopped = True
        if not self._active:
            self._accel = command.accel
            return command, False
        self._accel = max(-p["decel_mps2"], self._accel - p["jerk_mps3"] * dt)
        return Command(accel=self._accel, steer=command.steer), True
