"""Snap a pose onto the lane graph: nearby lanes pointing the pose's way."""
import math

import numpy as np

from common.scenario import Pose
from shuttle_sim.config import RouteConfig
from common.geometry import project
from shuttle_sim.planning.route.lane_graph import LaneGraph
from shuttle_sim.planning.route.search import GraphPosition


class SnapError(Exception):
    pass


def snap(graph: LaneGraph, pose: Pose, cfg: RouteConfig) -> list[GraphPosition]:
    point = np.array([pose.x, pose.y])
    candidates = []
    for node in graph.nodes.values():
        if node.bidirectional or len(node.centerline) < 2:
            continue
        distance, s, heading = project(node.centerline, point)
        turn = abs((heading - pose.yaw + math.pi) % (2 * math.pi) - math.pi)
        if distance <= cfg.snap_distance_m and turn <= math.radians(cfg.snap_heading_deg):
            candidates.append((distance, turn, GraphPosition(node.lane_id, s)))
    if not candidates:
        raise SnapError(f"no lane within {cfg.snap_distance_m} m and {cfg.snap_heading_deg}° of "
                        f"{pose}")
    nearest = min(c[0] for c in candidates)
    tied = [c for c in candidates if c[0] <= nearest + cfg.snap_tie_m]
    return [c[2] for c in sorted(tied, key=lambda c: (c[1], c[0]))]
