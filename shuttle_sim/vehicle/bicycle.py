"""Vehicle: kinematic bicycle model of the four-wheel-steered shuttle, about its point without
side slip; integrated exactly per step. Steering is the equivalent single-track angle."""
import math

from common.scenario import Pose
from shuttle_sim.kinematics import arc, traveled
from shuttle_sim.messages import Command, VehicleState


class Vehicle:
    def __init__(self, start: Pose, params: dict, speed: float = 0.0,
                 command: Command = Command(0.0, 0.0)) -> None:
        self._wheelbase_m = params["wheelbase_m"]
        self._max_steer_rad = math.radians(params["max_steer_deg"])
        self._state = VehicleState(t=0.0, x=start.x, y=start.y, yaw=start.yaw,
                                   speed=speed, steer=command.steer)

    @property
    def state(self) -> VehicleState:
        return self._state

    def apply(self, command: Command, dt: float) -> VehicleState:
        """Advance by dt under `command`; steering clamped, speed never below zero."""
        s = self._state
        steer = max(-self._max_steer_rad, min(self._max_steer_rad, command.steer))
        distance, speed = traveled(s.speed, command.accel, dt)
        dx, dy, dyaw = arc(s.yaw, distance, math.tan(steer) / self._wheelbase_m)
        self._state = VehicleState(t=s.t + dt, x=s.x + dx, y=s.y + dy, yaw=s.yaw + dyaw,
                                   speed=speed, steer=steer)
        return self._state
