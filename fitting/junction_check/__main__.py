"""Fit the junction check: python -m fitting.junction_check

From the data: where the shuttle stops before the stop line. Open-loop replay: the conflict zone
and commit point, then the decision delay and waiting time, scored on the recorded yield-or-go
decisions, when the shuttle yields and when it drives off."""
import itertools
import warnings

import numpy as np

from common.geometry import project
from common.params import load_params
from common.scenario import center_ahead_of_reference_m
from fitting.replay import calibration_runs, replay
from fitting.speed_profile.fit import planned_path
from fitting.write import write_params
from shuttle_sim.config import SimConfig
from shuttle_sim.control.junction_check import Gate, distance_to_conflict
from shuttle_sim.planning.junctions import junction_approaches
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.world.map import load_map

UP_M = np.arange(6.0, 20.1, 2.0)
DOWN_M = np.arange(0.0, 10.1, 2.5)
COMMIT_M = np.arange(4.0, 10.1, 1.0)
DELAY_S = np.round(np.arange(0.3, 1.51, 0.1), 2)
WAIT_S = np.arange(0.0, 3.01, 0.25)
NEAR_LINE_M = 3.0           # the slowest point within this of the stop line:
YIELD_MPS = 1.0             # a yield below this
STOPPED_MPS = 0.1           # a stop below this
TURN_MPS = 2.0              # yield decision: last time above this before the slowest point
DRIVE_OFF_MPS = 0.3         # drive-off: this much faster than the slowest point
WRONG_S = 3.0               # error of a wrong yield-or-go decision


class ReplayGate(Gate):
    """The model's gate, given whether the zone is occupied instead of the road users."""

    def occupied(self, busy: bool) -> bool:
        return busy


def junction_run(name: str) -> dict | None:
    """Per frame: front distance to the stop line, recorded speed, and the seen road users'
    distances to the conflict point; and the recorded decision."""
    vehicle = load_params("vehicle")
    front = center_ahead_of_reference_m(vehicle) + vehicle["length_m"] / 2
    run = replay(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = planned_path(run.scenario, SimConfig(), build_lane_graph(load_map()))
    approaches = junction_approaches(load_map(), path, load_params("junction_check"), front)
    if not approaches:
        return None
    approach = approaches[0]
    line, s, rows = np.column_stack([path.x, path.y]), 0.0, []
    for f in run.frames:
        _, s, _ = project(line, np.array([f.state.x, f.state.y]), s - 5, s + 5)
        d = [d for a in f.seen for lane in approach.lanes
             if (d := distance_to_conflict(lane, a)) is not None]
        rows.append((f.state.t, approach.stop_line_s_m - (s + front), f.state.speed, d))
    t, to_line, v = (np.array([r[k] for r in rows]) for k in range(3))
    near = np.flatnonzero(np.abs(to_line) < NEAR_LINE_M)
    k = near[np.argmin(v[near])] if len(near) else None
    rec = dict(yields=k is not None and v[k] < YIELD_MPS, t_yield=None, t_go=None, stop_gap=None)
    if rec["yields"]:
        rec["t_yield"] = float(t[np.flatnonzero((t < t[k]) & (v >= TURN_MPS))[-1]])
        off = np.flatnonzero((t > t[k]) & (v > v[k] + DRIVE_OFF_MPS))
        rec["t_go"] = float(t[off[0]]) if len(off) else None
        if v[k] < STOPPED_MPS:
            rec["stop_gap"] = float(to_line[k])
    return dict(name=name, approach=approach, rows=rows, **rec)


def decisions(run: dict, params: dict, delay: float) -> tuple[float | None, float | None]:
    """(yield start, drive-off) of the model's gate on the replayed drive."""
    gate = ReplayGate(run["approach"], params, delay)
    t_yield = t_go = None
    for t, to_line, v, d in run["rows"]:
        busy = any(-params["down_m"] <= x <= params["up_m"] for x in d)
        yields = gate.update(t, run["approach"].stop_line_s_m - to_line, busy, v)
        if yields and t_yield is None:
            t_yield = t
        elif not yields and t_yield is not None and t_go is None:
            t_go = t
    return t_yield, t_go


def error(run: dict, params: dict, delay: float) -> float:
    t_yield, t_go = decisions(run, params, delay)
    if (t_yield is not None) != run["yields"]:
        return WRONG_S
    if not run["yields"]:
        return 0.0
    e = abs(t_yield - run["t_yield"])
    if run["t_go"] is not None and t_go is not None:
        e += abs(t_go - run["t_go"])
    return e


def main() -> None:
    runs = [r for r in (junction_run(n) for n in calibration_runs()
                        if n.startswith("intersection")) if r]
    delay = load_params("perception")["delay_s"]
    params = load_params("junction_check")
    gaps = [r["stop_gap"] for r in runs if r["stop_gap"] is not None]
    stop_gap = float(np.median(gaps))
    print(f"{len(runs)} junction runs, {len(gaps)} stops: stop gap {stop_gap:.2f} m")

    def loss(p: dict) -> float:
        return float(np.mean([error(r, params | p, delay) for r in runs]))

    zone = min((dict(up_m=float(u), down_m=float(d), commit_m=float(c))
                for u, d, c in itertools.product(UP_M, DOWN_M, COMMIT_M)), key=loss)
    timing = min((dict(delay_s=float(dl), wait_s=float(w))
                  for dl, w in itertools.product(DELAY_S, WAIT_S)), key=lambda p: loss(zone | p))
    best = zone | timing
    print(f"zone {zone}, timing {timing}: mean error {loss(best):.2f} s")

    write_params("junction_check", best | dict(stop_gap_m=round(stop_gap, 2)),
                 {"up_m, down_m, commit_m, delay_s, wait_s":
                      f"open-loop replay on {len(runs)} junction runs, mean error "
                      f"{loss(best):.2f} s",
                  "stop_gap_m": f"median of {len(gaps)} recorded stops"})


if __name__ == "__main__":
    main()
