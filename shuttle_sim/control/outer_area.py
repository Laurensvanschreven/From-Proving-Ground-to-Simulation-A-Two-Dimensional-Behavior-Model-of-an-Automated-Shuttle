"""Outer area: slow down while a road user other than the leader is in it."""
import math

import numpy as np

from shuttle_sim.control.areas import arc_frame, outline
from shuttle_sim.control.braking import along, braking_curve
from shuttle_sim.messages import AgentState, Path, VehicleState


class OuterArea:
    def __init__(self, path: Path, params: dict, half_width_m: float, front_m: float) -> None:
        self._s = path.s
        self._p = params
        self._half_w = half_width_m
        self._front_m = front_m
        self._phase = None              # None, "braking" or "releasing"
        self._cap = None
        self._released_at = math.inf

    def occupied(self, state: VehicleState, curvature: float, agents: list[AgentState],
                 leader_id: str | None) -> bool:
        """Any road user but the leader within beside_m of the shuttle's side, from behind_m
        behind the front bumper to reach_m + headway_s * v ahead."""
        p = self._p
        length = p["reach_m"] + p["headway_s"] * state.speed
        for agent in agents:
            if agent.agent_id == leader_id:
                continue
            x, y = arc_frame(state, curvature, self._front_m, outline(agent))
            if ((np.abs(y) < self._half_w + p["beside_m"]) & (x >= -p["behind_m"])
                    & (x <= length)).any():
                return True
        return False

    def update(self, state: VehicleState, accel: float, s_m: float,
               occupied: bool) -> np.ndarray | None:
        """Speed cap along the path while slowing down or releasing, else None."""
        p = self._p
        if occupied and self._phase != "braking":
            if state.speed > 0.0:
                dist, speed = braking_curve(state.speed, min(accel, 0.0), p["decel_mps2"],
                                            p["onset_jerk_mps3"], p["release_jerk_mps3"], 0.0)
                self._cap = along(self._s, s_m, dist, speed)
            else:
                self._cap = np.zeros(len(self._s))
            self._phase = "braking"
        elif not occupied and self._phase == "braking":
            decel = max(-accel, 0.0)
            v_end = max(state.speed - decel ** 2 / (2 * p["release_jerk_mps3"]), 0.0)
            dist, speed = braking_curve(state.speed, -decel, decel + 1e-6, 1e6,
                                        p["release_jerk_mps3"], v_end)
            self._cap = along(self._s, s_m, dist, speed)
            self._phase, self._released_at = "releasing", state.t + decel / p["release_jerk_mps3"]
        elif self._phase == "releasing" and state.t >= self._released_at:
            self._phase, self._cap = None, None
        return self._cap
