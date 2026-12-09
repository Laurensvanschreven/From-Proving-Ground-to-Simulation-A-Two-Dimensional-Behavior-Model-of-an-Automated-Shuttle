"""Fit the safety corridor: python -m fitting.safety_corridor

From the data: emergency deceleration and jerk. Open-loop replay: corridor width, reach and
headway, scored on when the corridor first fires against the recorded emergency onsets."""
import itertools
import multiprocessing

import numpy as np

from common.params import load_params
from common.scenario import center_ahead_of_reference_m
from common.recorded import acceleration, emergency_onset
from fitting.replay import calibration_runs, replay
from fitting.write import write_params
from shuttle_sim.control.areas import arc_frame, outline
from shuttle_sim.world.scenario import load_scenario, split_of

BESIDE_M = np.round(np.arange(0.0, 0.85, 0.05), 2)
REACH_M = np.round(np.arange(0.5, 3.01, 0.25), 2)
HEADWAY_S = np.round(np.arange(0.0, 1.51, 0.1), 2)
MISS_S = 1.0            # error of a miss or a false alarm
EARLY_S = 3.0           # firing this long before the onset is a false alarm
MOVING_MPS = 0.2
LEVEL_SHARE = 0.9       # the level: from 90 % of the peak deceleration to standstill
STOPPED_MPS = 0.2
RAMP_FROM_MPS2 = 1.0        # the ramp's start


def braking(name: str) -> tuple[float, float] | None:
    """(level, jerk) of the run's emergency brake: the median deceleration once it reaches
    LEVEL_SHARE of its peak, and the mean jerk of the ramp from RAMP_FROM_MPS2 to the level."""
    ego = load_scenario(name, split_of(name)).recorded_ego
    onset = emergency_onset(ego)
    if onset is None:
        return None
    t, a = ego.t, acceleration(ego)
    after = t >= onset
    peak = a[after].min()
    reached = np.flatnonzero(after & (a <= LEVEL_SHARE * peak))[0]
    stop = np.flatnonzero((t > t[reached]) & (ego.speed < STOPPED_MPS))
    end = stop[0] if len(stop) else len(t)
    level = -float(np.median(a[reached:end]))
    start = np.flatnonzero((t < t[reached]) & (a > -RAMP_FROM_MPS2))[-1]
    jerk = (level - RAMP_FROM_MPS2) / max(t[reached] - t[start], 1e-3)
    return level, float(jerk)


def nearest_ahead(name: str) -> dict:
    """Per frame and width: the nearest outline point ahead of the rear within that width."""
    vehicle = load_params("vehicle")
    front = center_ahead_of_reference_m(vehicle) + vehicle["length_m"] / 2
    half, length = vehicle["width_m"] / 2, vehicle["length_m"]
    run = replay(name)
    t = np.array([f.state.t for f in run.frames])
    v = np.array([f.state.speed for f in run.frames])
    x_min = np.full((len(t), len(BESIDE_M)), np.inf)
    for i, frame in enumerate(run.frames):
        if v[i] < MOVING_MPS:
            continue
        for agent in frame.seen:
            x, y = arc_frame(frame.state, frame.curvature, front, outline(agent))
            y, behind_rear = np.abs(y), x >= -length
            for w, beside in enumerate(BESIDE_M):
                inside = behind_rear & (y < half + beside)
                if inside.any():
                    x_min[i, w] = min(x_min[i, w], float(x[inside].min()))
    return dict(t=t, v=v, x_min=x_min, onset=emergency_onset(run.scenario.recorded_ego))


def error(run: dict, w: int, reach: float, headway: float, stopping: float) -> float:
    v = run["v"]
    fires = run["x_min"][:, w] <= reach + headway * v + v ** 2 / (2 * stopping)
    first = run["t"][fires][0] if fires.any() else None
    if run["onset"] is None:
        return 0.0 if first is None else MISS_S
    if first is None or first < run["onset"] - EARLY_S:
        return MISS_S
    return float(first - run["onset"])


def main() -> None:
    names = calibration_runs()
    brakes = [b for b in map(braking, names) if b is not None]
    decel = float(np.median([b[0] for b in brakes]))
    jerk = float(np.median([b[1] for b in brakes]))
    print(f"{len(brakes)} emergency brakes: level {decel:.2f} m/s^2, jerk {jerk:.1f} m/s^3")

    with multiprocessing.get_context("fork").Pool() as pool:
        runs = pool.map(nearest_ahead, names)
    stopping = load_params("safety_corridor")["stopping_decel_mps2"]
    scores = []
    for (w, beside), reach, headway in itertools.product(enumerate(BESIDE_M), REACH_M, HEADWAY_S):
        e = np.array([error(r, w, reach, headway, stopping) for r in runs])
        scores.append((float(np.sqrt(np.mean(e ** 2))), float(beside), float(reach), float(headway)))
    loss, beside, reach, headway = min(scores)
    print(f"corridor: beside {beside} m, reach {reach} m, headway {headway} s, "
          f"RMS onset error {loss:.3f} s")

    write_params("safety_corridor",
                 dict(beside_m=beside, reach_m=reach, headway_s=headway,
                      decel_mps2=round(decel, 2), jerk_mps3=round(jerk, 1)),
                 {"beside_m, reach_m, headway_s": f"open-loop replay on {len(runs)} calibration "
                                                  f"runs, RMS onset error {loss:.2f} s",
                  "decel_mps2, jerk_mps3": f"median of {len(brakes)} recorded emergency brakes"})


if __name__ == "__main__":
    main()
