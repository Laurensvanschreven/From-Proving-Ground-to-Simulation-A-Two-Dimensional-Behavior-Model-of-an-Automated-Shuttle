"""Messages passed between the parts of the simulation. SI units, local site frame."""
from dataclasses import dataclass, field

import numpy as np

from common.scenario import Pose


@dataclass(frozen=True)
class AgentState:
    """Where another road user is at one moment."""
    agent_id: str
    kind: str
    length_m: float
    width_m: float
    pose: Pose
    speed: float


@dataclass(frozen=True)
class Path:
    """Reference path, evenly spaced."""
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    s: np.ndarray
    curvature: np.ndarray


@dataclass(frozen=True)
class SafetyCheck:
    """Which areas hold a road user."""
    corridor: bool
    outer: bool


@dataclass(frozen=True)
class ConflictLane:
    """A lane that crosses or merges with the shuttle's path."""
    centerline: np.ndarray   # (n, 2), driving direction
    s_conflict_m: float      # along the lane to the conflict point
    half_width_m: float


@dataclass(frozen=True)
class JunctionApproach:
    """A junction on the path where the shuttle may give way."""
    stop_line_s_m: float     # along the path
    lanes: tuple[ConflictLane, ...]
    stop_line: np.ndarray | None = None   # (2, 2) stripe ends, for drawing


@dataclass(frozen=True)
class VehicleState:
    t: float
    x: float
    y: float
    yaw: float
    speed: float
    steer: float


@dataclass(frozen=True)
class Command:
    accel: float
    steer: float


@dataclass
class Result:
    """One entry per control update."""
    scenario_name: str
    states: list[VehicleState] = field(default_factory=list)
    commands: list[Command] = field(default_factory=list)
    speed_limits: list[float] = field(default_factory=list)
    asks: list[dict[str, float]] = field(default_factory=list)
    checks: list[SafetyCheck] = field(default_factory=list)
    yielding: list[bool] = field(default_factory=list)
    emergency_times: list[float] = field(default_factory=list)
    solver_failure_times: list[float] = field(default_factory=list)
    reached_goal: bool = False
    emergency_stop_time: float | None = None
    stopped_behind_time: float | None = None  # behind a parked leader
    collision_time: float | None = None
    collided_with: str | None = None
