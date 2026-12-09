"""Fit the car-following spring in closed loop: python -m fitting.following.spring

Each setting simulates the calibration runs with a leader; the loss is the mean over the runs of
|following-gap difference| / GAP_TOL_M + speed RMSE / SPEED_TOL_MPS, both against the recording."""
import itertools
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common.params import load_params
from common.recorded import to_goal
from common.scenario import body_centers, center_ahead_of_reference_m
from evaluation.behavior import GRID_S, compare
from evaluation.run import TAIL_S, on_grid
from fitting.write import write_params
from shuttle_sim.config import SimConfig
from shuttle_sim.simulation import simulate
from shuttle_sim.world.scenario import load_scenario, split_of, usable

ALPHA = (0.03, 0.06, 0.1, 0.15, 0.25)
BETA = (0.2, 0.4, 0.6, 0.8)
GAP = (1.0, 3.0, 5.0)
GAP_TOL_M = 1.0
SPEED_TOL_MPS = 0.2
FOLLOWING = ("vehicle_following", "vehicle_following_emergency_brake", "cut_in", "cut_in_30_kph",
             "lane_change", "parallel", "parallel_right")


def score(job) -> tuple[float, float] | None:
    """(gap difference, speed RMSE) of one run at one spring; None without a common leader."""
    name, spring = job
    vehicle = load_params("vehicle")
    run = simulate(name, SimConfig(), overrides={"following": spring})
    sc = load_scenario(name, split_of(name))
    _, n = to_goal(sc, vehicle["no_slip_behind_gps_m"])
    t_end = float(sc.recorded_ego.t[n - 1])
    ahead = center_ahead_of_reference_m(vehicle)
    rec = body_centers(sc.recorded_ego, vehicle["gps_ahead_of_center_m"])
    rec_track = np.column_stack([rec.t, rec.x, rec.y, rec.yaw, rec.speed])
    sim_track = np.array([(s.t, s.x + ahead * math.cos(s.yaw), s.y + ahead * math.sin(s.yaw),
                           s.yaw, s.speed) for s in run.result.states])
    grid = np.arange(float(rec.t[0]), t_end + TAIL_S + 1e-9, GRID_S)
    gap = compare(sc, on_grid(rec_track, grid), on_grid(sim_track, grid), t_end, vehicle)
    if "gap_diff_m" not in gap:
        return None
    t = sc.recorded_ego.t[:n]
    v_sim = np.interp(t, sim_track[:, 0], sim_track[:, 4], right=0.0)
    rmse = float(np.sqrt(np.mean((v_sim - sc.recorded_ego.speed[:n]) ** 2)))
    return gap["gap_diff_m"], rmse


def loss(results: list) -> float:
    r = [x for x in results if x is not None]
    return float(np.mean([abs(g) / GAP_TOL_M + v / SPEED_TOL_MPS for g, v in r]))


def main() -> None:
    names = [n for n in usable("calibration") if n.split("/")[0] in FOLLOWING]
    settings = [dict(hold_gain_per_s=a, hold_lead_share=b, hold_gap_m=g)
                for a, b, g in itertools.product(ALPHA, BETA, GAP)]
    jobs = [(n, s) for s in settings for n in names]
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(score, jobs, chunksize=2))
    k = len(names)
    table = sorted((loss(out[i * k:(i + 1) * k]), i) for i in range(len(settings)))
    for value, i in table[:5]:
        r = [x for x in out[i * k:(i + 1) * k] if x is not None]
        print(f"{settings[i]}: loss {value:.2f}, median gap diff "
              f"{np.median([g for g, _ in r]):+.1f} m, median speed RMSE "
              f"{np.median([v for _, v in r]):.2f} m/s ({len(r)} runs)")
    best_loss, best = table[0]
    write_params("following", settings[best],
                 {"hold_gain_per_s, hold_gap_m, hold_lead_share":
                      f"closed-loop grid on {k} calibration runs with a leader, loss {best_loss:.2f}"})


if __name__ == "__main__":
    main()
