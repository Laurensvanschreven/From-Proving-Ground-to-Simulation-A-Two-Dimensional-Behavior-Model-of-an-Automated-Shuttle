"""Geometry shared by the outer area and the safety corridor."""
import math

import numpy as np

from shuttle_sim.messages import AgentState, VehicleState

POINTS_PER_EDGE = 12
STRAIGHT_KAPPA = 1e-4


def outline(agent: AgentState) -> np.ndarray:
    """Points along the road user's rectangle."""
    c, s = math.cos(agent.pose.yaw), math.sin(agent.pose.yaw)
    half_l, half_w = agent.length_m / 2, agent.width_m / 2
    corners = np.array([[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]])
    f = np.linspace(0, 1, POINTS_PER_EDGE, endpoint=False)[:, None]
    pts = np.concatenate([corners[i] + (corners[(i + 1) % 4] - corners[i]) * f for i in range(4)])
    return np.column_stack([agent.pose.x + pts[:, 0] * c - pts[:, 1] * s,
                            agent.pose.y + pts[:, 0] * s + pts[:, 1] * c])


def arc_frame(state: VehicleState, curvature: float, front_m: float,
              pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points as (along the arc from the front bumper, beside the arc), the arc at the path's
    curvature through the shuttle."""
    c, s = math.cos(state.yaw), math.sin(state.yaw)
    dx, dy = pts[:, 0] - state.x, pts[:, 1] - state.y
    bx, by = dx * c + dy * s, -dx * s + dy * c
    if abs(curvature) < STRAIGHT_KAPPA:
        return bx - front_m, by
    r = 1.0 / curvature
    along = abs(r) * np.arctan2(bx, (r - by) * np.sign(r))
    return along - front_m, np.sign(r) * (abs(r) - np.hypot(bx, by - r))
