"""Other road users replayed from their recorded tracks; parked at their last pose after."""
import numpy as np

from common.scenario import Agent, Pose
from shuttle_sim.messages import AgentState


class ReplayedAgents:
    def __init__(self, agents: tuple[Agent, ...], start_t: float = 0.0) -> None:
        """`start_t`: the recording's time at simulation time 0 (a rolling start)."""
        self._agents = agents
        self._yaw = [np.unwrap(a.track.yaw) for a in agents]
        self._start_t = start_t

    def parked(self, agent_id: str, t: float) -> bool:
        """Whether the agent's recording has ended by time `t`, so it stands where it stopped."""
        agent = next((a for a in self._agents if a.agent_id == agent_id), None)
        return agent is not None and t + self._start_t > agent.track.t[-1]

    def at(self, t: float) -> list[AgentState]:
        """Interpolated state of every agent whose recording has started by time `t`."""
        t = t + self._start_t
        out = []
        for agent, yaw in zip(self._agents, self._yaw):
            tr = agent.track
            if t < tr.t[0]:
                continue
            parked = t > tr.t[-1]
            pose = Pose(float(np.interp(t, tr.t, tr.x)), float(np.interp(t, tr.t, tr.y)),
                        float(np.interp(t, tr.t, yaw)))
            out.append(AgentState(agent.agent_id, agent.kind, agent.length_m, agent.width_m, pose,
                                  0.0 if parked else float(np.interp(t, tr.t, tr.speed))))
        return out
