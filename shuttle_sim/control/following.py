"""Car following: the leader, and the lower of two speeds: the speed from which the shuttle can
still stop min_gap_m behind it at decel_mps2 (Gipps' safe speed, own-speed form), and a spring on
the gap, hold_gain_per_s * (gap - hold_gap_m) + hold_lead_share * leader speed.

Gipps 1981, A behavioural car-following model for computer simulation, Transp. Res. B 15(2),
doi:10.1016/0191-2615(81)90037-0."""
import math

import numpy as np

from shuttle_sim.messages import AgentState, Path

LOOKUP_BEHIND_M, LOOKUP_AHEAD_M = 10.0, 10.0   # path window around the front bumper


class Following:
    def __init__(self, path: Path, params: dict, front_m: float) -> None:
        self._path = path
        self._yaw = np.unwrap(path.yaw)
        self._p = params
        self._front_m = front_m

    def leader(self, s_m: float, agents: list[AgentState]) -> tuple[str, float, float] | None:
        """(id, gap, speed along the path) of the nearest road user ahead, within lane_half_m of
        the path and range_m, driving the same way."""
        p, path = self._p, self._path
        front = s_m + self._front_m
        lo = int(np.searchsorted(path.s, front - LOOKUP_BEHIND_M))
        hi = int(np.searchsorted(path.s, front + p["range_m"] + LOOKUP_AHEAD_M))
        near = np.column_stack([path.x[lo:hi], path.y[lo:hi]])
        if len(near) == 0:
            return None
        best = None
        for agent in agents:
            u = np.array([math.cos(agent.pose.yaw), math.sin(agent.pose.yaw)]) * agent.length_m / 2
            center = np.array([agent.pose.x, agent.pose.y])
            ends = np.array([center - u, center + u])
            i = lo + np.argmin(((near[None, :, :] - ends[:, None, :]) ** 2).sum(axis=2), axis=1)
            k = int(np.argmin(path.s[i]))
            j, end = int(i[k]), ends[k]
            dx, dy = end[0] - path.x[j], end[1] - path.y[j]
            c, s = math.cos(path.yaw[j]), math.sin(path.yaw[j])
            station, offset = path.s[j] + dx * c + dy * s, -dx * s + dy * c
            turn = (agent.pose.yaw - self._yaw[j] + math.pi) % (2 * math.pi) - math.pi
            gap = station - front
            if (abs(offset) <= p["lane_half_m"] and 0.0 <= gap <= p["range_m"]
                    and station <= path.s[-1] and abs(math.degrees(turn)) <= p["same_way_deg"]
                    and (best is None or gap < best[1])):
                best = (agent.agent_id, gap, agent.speed * math.cos(turn))
        return best

    def update(self, s_m: float, agents: list[AgentState]) -> tuple[np.ndarray, str | None]:
        """Speed cap along the path (inf without a leader) and the leader's id."""
        cap = np.full(len(self._path.s), np.inf)
        found = self.leader(s_m, agents)
        if found is None:
            return cap, None
        leader_id, gap, v_lead = found
        cap[:] = follow_speed(self._p, gap, v_lead)
        return cap, leader_id


def follow_speed(p: dict, gap: float, v_lead: float) -> float:
    """min(safe speed at the gap edge, spring on the gap)."""
    edge = math.sqrt(2.0 * p["decel_mps2"] * max(gap - p["min_gap_m"], 0.0))
    spring = p["hold_gain_per_s"] * (gap - p["hold_gap_m"]) + p["hold_lead_share"] * v_lead
    return max(min(edge, spring), 0.0)
