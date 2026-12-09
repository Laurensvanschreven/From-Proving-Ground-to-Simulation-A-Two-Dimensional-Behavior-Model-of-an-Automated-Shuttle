"""One run: simulate from the launch and compare with the recorded drive up to the goal. The
simulated shuttle stands where it stopped once its run has ended."""
import math

import numpy as np

from common.params import load_params
from common.recorded import emergency_onset, to_goal
from common.scenario import body_centers, center_ahead_of_reference_m
from evaluation.behavior import GRID_S, compare
from evaluation.ttc import boxes, min_ttc, overlapping
from shuttle_sim.config import SimConfig
from shuttle_sim.simulation import simulate
from shuttle_sim.world.agents import ReplayedAgents
from shuttle_sim.world.scenario import split_of

SMOOTH_S = 1.0              # logged acceleration averaged over this
LAUNCH_S = 4.0              # launch: mean acceleration over the first LAUNCH_S
HOLD_S, HOLD_MPS2 = 3.0, 0.05   # held speed: |acceleration| below HOLD_MPS2 for HOLD_S
MOVING_MPS = 1.0
SAMPLE_S = 0.1              # recorded drive sampled for TTC
TAIL_S = 5.0                # drives continued past the goal, to see a stop whole


def smooth(t: np.ndarray, x: np.ndarray, window_s: float = SMOOTH_S) -> np.ndarray:
    n = min(max(1, int(round(window_s / max(np.median(np.diff(t)), 1e-6)))), len(x))
    return np.convolve(x, np.ones(n) / n, mode="same")


def held_speed(t: np.ndarray, v: np.ndarray) -> float:
    """Median speed on stretches held for at least HOLD_S while moving."""
    vs = smooth(t, v)
    held = (np.abs(np.gradient(vs, t)) < HOLD_MPS2) & (vs > MOVING_MPS)
    keep, start = np.zeros(len(t), bool), None
    for i, h in enumerate(np.r_[held, False]):
        if h and start is None:
            start = i
        elif not h and start is not None:
            if t[i - 1] - t[start] >= HOLD_S:
                keep[start:i] = True
            start = None
    return float(np.median(vs[keep])) if keep.any() else math.nan


def collided(poses, agents, vehicle: dict) -> bool:
    """Whether the shuttle's box, (t, x, y, yaw) of its center, overlaps a road user."""
    for t, x, y, yaw in poses:
        own = boxes(x, y, yaw, vehicle["length_m"], vehicle["width_m"])
        for a in agents.at(t):
            other = boxes(a.pose.x, a.pose.y, a.pose.yaw, a.length_m, a.width_m)
            if overlapping(own[None], other[None])[0]:
                return True
    return False


def on_grid(track: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """(t, x, y, yaw, speed) at the grid times; standing at its end after it."""
    out = [grid] + [np.interp(grid, track[:, 0], q)
                    for q in (track[:, 1], track[:, 2], np.unwrap(track[:, 3]))]
    out.append(np.interp(grid, track[:, 0], track[:, 4], right=0.0))
    return np.column_stack(out)


def evaluate(name: str) -> dict:
    vehicle = load_params("vehicle")
    run = simulate(name, SimConfig(), split=split_of(name))
    scenario, result = run.world.scenario, run.result
    ego = scenario.recorded_ego
    agents = ReplayedAgents(scenario.agents)
    ahead = center_ahead_of_reference_m(vehicle)
    size = (vehicle["length_m"], vehicle["width_m"])

    # recorded drive up to the goal (reference point), simulated drive at the same times
    rec_xy, n = to_goal(scenario, vehicle["no_slip_behind_gps_m"])
    t, v_rec = ego.t[:n], ego.speed[:n]
    t_end = float(t[-1])
    sim = np.array([(s.t, s.x, s.y, s.speed) for s in result.states])
    sim_xy = np.column_stack([np.interp(t, sim[:, 0], sim[:, 1]),
                              np.interp(t, sim[:, 0], sim[:, 2])])
    v_sim = np.interp(t, sim[:, 0], sim[:, 3], right=0.0)

    # body centers: recorded and simulated
    rec_c = body_centers(ego, vehicle["gps_ahead_of_center_m"])
    rec_track = np.column_stack([rec_c.t, rec_c.x, rec_c.y, rec_c.yaw, rec_c.speed])
    sim_track = np.array([(s.t, s.x + ahead * math.cos(s.yaw), s.y + ahead * math.sin(s.yaw),
                           s.yaw, s.speed) for s in result.states])
    scored = lambda track: [tuple(p[:4]) for p in track if p[0] <= t_end]

    # accelerations: applied, and logged averaged over SMOOTH_S
    a_sim = np.array([c.accel for c in result.commands])
    logged = (np.isfinite(ego.accel) if ego.accel is not None else np.zeros(len(ego.t), bool))
    logged &= ego.t <= t_end
    a_rec = (ego.t[logged], smooth(ego.t[logged], ego.accel[logged])) if logged.sum() > 1 else None

    rec_onset = emergency_onset(ego, t_end)
    sim_onset = next((e for e in result.emergency_times if e <= t_end), None)
    row = dict(scenario=name, split=split_of(name), category=name.split("/")[0],
               duration_s=t_end,
               ade_m=float(np.hypot(*(sim_xy - rec_xy).T).mean()),
               speed_rmse_mps=float(math.sqrt(np.mean((v_sim - v_rec) ** 2))),
               held_speed_diff_mps=held_speed(t, v_sim) - held_speed(t, v_rec),
               rec_emergency=rec_onset is not None, sim_emergency=sim_onset is not None,
               rec_onset_s=rec_onset, sim_onset_s=sim_onset,
               rec_collided=collided(scored(rec_track), agents, vehicle),
               sim_collided=collided(scored(sim_track), agents, vehicle))
    if t_end >= LAUNCH_S:
        row["launch_diff_mps2"] = float((np.interp(LAUNCH_S, t, v_sim)
                                         - np.interp(LAUNCH_S, t, v_rec)) / LAUNCH_S)
    if a_rec is not None:
        a_s = a_sim[sim[:, 0] <= t_end]
        row["peak_accel_diff_mps2"] = float(a_s.max() - a_rec[1].max())
        row["peak_decel_diff_mps2"] = float(a_s.min() - a_rec[1].min())

    # 2D TTC, recorded and simulated, over the scored drive
    rec_s = np.arange(rec_c.t[0], rec_c.t[-1], SAMPLE_S)
    rec_s = on_grid(rec_track, rec_s[rec_s <= t_end])
    row["rec_ttc_s"] = min_ttc([tuple(p) for p in rec_s], agents, size)
    row["sim_ttc_s"] = min_ttc([tuple(p) for p in sim_track if p[0] <= t_end], agents, size)

    # following gap and stops, both drives on one grid
    grid = np.arange(float(rec_c.t[0]), t_end + TAIL_S + 1e-9, GRID_S)
    row.update(compare(scenario, on_grid(rec_track, grid), on_grid(sim_track, grid), t_end,
                       vehicle))

    # time series for the figures
    row.update(_t=t, _rec_xy=rec_xy, _rec_v=v_rec, _sim=sim, _a_sim=a_sim, _a_rec=a_rec,
               _path=np.column_stack([run.path.x, run.path.y]))
    return row
