"""Every recorded moment with a leader: shuttle speed, gap and leader speed, the leader found by
the model's own rule along the driven path."""
import warnings

import numpy as np

from common.params import load_params
from common.scenario import Pose, center_ahead_of_reference_m
from fitting.speed_profile.fit import driven_path
from shuttle_sim.config import SimConfig
from shuttle_sim.control.following import Following
from shuttle_sim.messages import AgentState
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.world.map import load_map
from shuttle_sim.world.scenario import load_scenario, split_of, usable

KINDS = ("vehicle_following", "vehicle_following_emergency_brake", "cut_in", "cut_in_30_kph")
DT = 0.1
MAX_GAP_M = 40.0
WINDOW_M = 5.0              # station searched around the last one


def leader_moments(name: str, graph) -> dict:
    """The recorded drive every DT with the leader's gap and speed (NaN without a leader)."""
    sc = load_scenario(name, split_of(name))
    vehicle = load_params("vehicle")
    behind = vehicle["no_slip_behind_gps_m"]
    path = driven_path(sc, SimConfig(), graph)
    follow = Following(path, load_params("following"),
                       center_ahead_of_reference_m(vehicle) + vehicle["length_m"] / 2)
    ego, agent = sc.recorded_ego, sc.agents[0]
    tr = agent.track
    t = np.arange(ego.t[0], min(ego.t[-1], tr.t[-1]), DT)
    yaw = np.interp(t, ego.t, np.unwrap(ego.yaw))
    rx = np.interp(t, ego.t, ego.x) - behind * np.cos(yaw)
    ry = np.interp(t, ego.t, ego.y) - behind * np.sin(yaw)
    s, last = np.empty(len(t)), 0.0
    for k, (x, y) in enumerate(zip(rx, ry)):
        lo = int(np.searchsorted(path.s, last - WINDOW_M))
        hi = int(np.searchsorted(path.s, last + WINDOW_M + 20.0))
        d = (path.x[lo:hi] - x) ** 2 + (path.y[lo:hi] - y) ** 2
        last = s[k] = path.s[lo + int(np.argmin(d))] if hi > lo else last
    gap, v_lead = np.full(len(t), np.nan), np.full(len(t), np.nan)
    tyaw = np.unwrap(tr.yaw)
    for k, tk in enumerate(t):
        if tk < tr.t[0]:
            continue
        a = AgentState("target", "vehicle", agent.length_m, agent.width_m,
                       Pose(*(float(np.interp(tk, tr.t, q)) for q in (tr.x, tr.y, tyaw))),
                       float(np.interp(tk, tr.t, tr.speed)))
        found = follow.leader(float(s[k]), [a])
        if found is not None:
            gap[k], v_lead[k] = found[1], found[2]
    return dict(t=t, v=np.interp(t, ego.t, ego.speed), gap=gap, v_lead=v_lead)


def runs() -> list[dict]:
    """leader_moments of every calibration run with a leader."""
    graph = build_lane_graph(load_map())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [leader_moments(n, graph) for n in usable("calibration")
                if n.split("/")[0] in KINDS]


def moments(delay_s: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(speed, gap, leader speed) of every moment with a leader within MAX_GAP_M; gap and leader
    speed as seen `delay_s` earlier."""
    lag = int(round(delay_s / DT))
    v, g, vl = [], [], []
    for r in runs():
        speed, gap, lead = r["v"][lag:], r["gap"][:len(r["gap"]) - lag], r["v_lead"][:len(r["v_lead"]) - lag]
        ok = np.isfinite(gap) & (gap < MAX_GAP_M)
        v.append(speed[ok]); g.append(gap[ok]); vl.append(np.maximum(lead[ok], 0.0))
    return tuple(np.concatenate(x) for x in (v, g, vl))
