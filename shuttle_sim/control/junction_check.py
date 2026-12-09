"""Junction check: give way while a vehicle is in the conflict zone, stopping at the stop line."""
import math

import numpy as np

from shuttle_sim.control.braking import braking_curve
from shuttle_sim.messages import AgentState, ConflictLane, JunctionApproach, Path, VehicleState
from shuttle_sim.module import Delayed

HEADING_DEG = 45.0          # a road user drives along a lane within this heading
STOOD_MPS = 0.1             # standstill
HARDEST_MPS2 = 5.0          # a stop short of room brakes at most this hard
HARDEST_JERK_MPS3 = 10.0    # and with at most this jerk


def distance_to_conflict(lane: ConflictLane, agent: AgentState) -> float | None:
    """The road user's distance along the lane to the conflict point (negative: past it); None
    when it is not on the lane."""
    pts = lane.centerline
    seg = np.diff(pts, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    rel = np.array([agent.pose.x, agent.pose.y]) - pts[:-1]
    f = np.clip((rel * seg).sum(axis=1) / np.maximum(seg_len ** 2, 1e-9), 0.0, 1.0)
    off = np.hypot(*(rel - seg * f[:, None]).T)
    k = int(np.argmin(off))
    if off[k] > lane.half_width_m:
        return None
    heading = math.atan2(seg[k, 1], seg[k, 0])
    if abs(math.degrees((agent.pose.yaw - heading + math.pi) % (2 * math.pi) - math.pi)) > HEADING_DEG:
        return None
    along = float(np.r_[0.0, np.cumsum(seg_len)][k] + f[k] * seg_len[k])
    return lane.s_conflict_m - along


class Gate:
    """The yield decision at one junction."""

    def __init__(self, approach: JunctionApproach, params: dict, perception_delay_s: float) -> None:
        self.approach = approach
        self._p = params
        self._state = "approaching"     # approaching, yielding or through
        self._clear_since = None
        self._stood = False
        self._decision = Delayed(max(params["delay_s"] - perception_delay_s, 0.0))

    def occupied(self, agents: list[AgentState]) -> bool:
        """A vehicle from up_m before to down_m past the conflict point on any conflicting lane."""
        for agent in agents:
            for lane in self.approach.lanes:
                d = distance_to_conflict(lane, agent)
                if d is not None and -self._p["down_m"] <= d <= self._p["up_m"]:
                    return True
        return False

    def update(self, t: float, front_s_m: float, agents: list[AgentState], speed: float) -> bool:
        """Whether the shuttle gives way."""
        p = self._p
        to_line = self.approach.stop_line_s_m - front_s_m
        busy = self.occupied(agents)
        if self._state == "approaching":
            if to_line <= p["commit_m"]:
                self._state = "through"
            elif busy and to_line <= p["check_from_m"]:
                self._state, self._clear_since, self._stood = "yielding", None, False
        elif self._state == "yielding":
            self._stood |= speed < STOOD_MPS
            if busy:
                self._clear_since = None
            elif not self._stood:
                self._state = "through"
            elif self._clear_since is None:
                self._clear_since = t
            if (self._state == "yielding" and not busy and self._clear_since is not None
                    and t - self._clear_since >= p["wait_s"]):
                self._state = "through"
        return self._decision.update(t, self._state == "yielding")


class JunctionCheck:
    def __init__(self, path: Path, approaches: tuple[JunctionApproach, ...], params: dict,
                 stop: tuple[float, float, float], front_m: float,
                 perception_delay_s: float) -> None:
        """`stop`: the speed profile's stop (deceleration, onset jerk, end jerk)."""
        self._s = path.s
        self._p = params
        self._stop = stop
        self._front_m = front_m
        self.gates = [Gate(a, params, perception_delay_s) for a in approaches]
        self._cap = None

    def update(self, state: VehicleState, accel: float, s_m: float,
               agents: list[AgentState]) -> np.ndarray | None:
        """Speed cap along the path while giving way, else None."""
        stop_line = None
        for gate in self.gates:
            if gate.update(state.t, s_m + self._front_m, agents, state.speed) and stop_line is None:
                stop_line = gate.approach.stop_line_s_m
        if stop_line is None:
            self._cap = None
        elif self._cap is None:
            self._cap = self._stop_cap(state, accel, s_m,
                                       stop_line - self._p["stop_gap_m"] - self._front_m)
        return self._cap

    def _stop_cap(self, state: VehicleState, accel: float, s_m: float,
                  stop_s: float) -> np.ndarray:
        """The profile's stop ending at stop_s; scaled up when there is no room for it."""
        rate, onset, end = self._stop
        room = stop_s - s_m
        for f in np.arange(1.0, HARDEST_MPS2 / rate + 1e-9, 0.05):
            dist, speed = braking_curve(max(state.speed, 0.0), min(accel, 0.0) if f > 1 else 0.0,
                                        f * rate, min(f * onset, HARDEST_JERK_MPS3),
                                        min(f * end, HARDEST_JERK_MPS3), 0.0)
            if dist[-1] <= room:
                break
        start = max(stop_s - dist[-1], s_m)
        cap = np.interp(self._s - start, dist, speed, left=np.inf, right=0.0)
        return np.where(self._s < start, np.inf, cap)
