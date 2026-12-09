"""The recorded runs of each data set, up to the goal, for the data figures."""
import functools

import numpy as np

from common.params import load_params
from common.recorded import emergency_onset, to_goal
from common.scenario import body_centers
from evaluation.run import collided
from shuttle_sim.world.agents import ReplayedAgents
from shuttle_sim.world.scenario import load_scenario, split_of, usable

# scenario category -> scenario type in the tables
KIND = {"cut_in": "cut-in", "cut_in_30_kph": "cut-in", "lane_change": "lane change",
        "intersection_yield_arriving_vehicle_left": "junction yield",
        "intersection_yield_arriving_vehicle_right": "junction yield",
        "intersection_yield_right": "junction yield",
        "intersection_yield_wo_any_object_general": "junction yield",
        "intersection_yield_static_vehicle": "static vehicle",
        "parallel": "beside shuttle", "parallel_right": "beside shuttle",
        "vehicle_following": "car following", "vehicle_following_emergency_brake": "car following",
        "vehicle_following_oscillating_speed": "oscillating leader",
        "bus_stop_car_disturbing": "bus stop", "pedestrian_crossing": "pedestrian crossing",
        "cyclist_crossing": "cyclist crossing", "cyclist_following": "cyclist following",
        "cyclist_opposite": "cyclist oncoming"}


@functools.lru_cache(maxsize=None)
def runs(split: str) -> list[dict]:
    """Per run: name, category, scenario, recorded times and reference-point path to the goal,
    emergency brake and collision."""
    vehicle = load_params("vehicle")
    out = []
    for name in usable(split):
        sc = load_scenario(name, split_of(name))
        xy, n = to_goal(sc, vehicle["no_slip_behind_gps_m"])
        t = sc.recorded_ego.t[:n]
        center = body_centers(sc.recorded_ego, vehicle["gps_ahead_of_center_m"])
        poses = [(c[0], c[1], c[2], c[3]) for c in zip(center.t, center.x, center.y, center.yaw)
                 if c[0] <= t[-1]]
        out.append(dict(scenario=name, category=name.split("/")[0], split=split_of(name),
                        scenario_data=sc, t=t, xy=xy, duration_s=float(t[-1]),
                        distance_m=float(np.hypot(*np.diff(xy, axis=0).T).sum()),
                        emergency=emergency_onset(sc.recorded_ego, float(t[-1])) is not None,
                        collided=collided(poses, ReplayedAgents(sc.agents), vehicle)))
    return out
