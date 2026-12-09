"""Fit the outer area: python -m fitting.outer_area

From the data: slowdown deceleration (the firm braking level) and its onset and release jerks.
Open-loop replay: width beside and reach behind the front bumper, scored on the first braking
reaction to the other vehicle."""
import itertools
import warnings

import numpy as np
from scipy.optimize import curve_fit

from common.params import load_params
from common.scenario import center_ahead_of_reference_m
from fitting.outer_area.levels import group_means, groups, pieces
from common.recorded import acceleration, reactions
from fitting.replay import calibration_runs, replay
from fitting.speed_profile.fit import JERK_BOUND, ramp
from fitting.write import write_params
from shuttle_sim.control.outer_area import OuterArea
from shuttle_sim.control.safety_corridor import SafetyCorridor
from shuttle_sim.messages import Path
from shuttle_sim.world.scenario import load_scenario, split_of

CATEGORIES = ("cut_in", "cut_in_30_kph", "lane_change", "parallel", "parallel_right")
BESIDE_M = np.round(np.arange(0.2, 2.01, 0.1), 2)
BEHIND_M = np.round(np.arange(0.0, 6.01, 0.5), 2)
LEAD_S, WINDOW_S = 6.0, 12.0    # episode: from LEAD_S before the interaction, WINDOW_S long
HARD_MPS2 = -1.0
MISS_S = 1.0
BEFORE_S, RELEASED_S, UP_TO_S = 1.5, 0.5, 6.0   # window of a slowdown for the jerk fit
LET_GO_MPS2 = -0.15


def fit_braking(t: np.ndarray, v: np.ndarray) -> np.ndarray | None:
    """(v0, rate, onset jerk, release jerk, t0, t_end) of one braking, or None."""
    try:
        return curve_fit(ramp, t, -v, p0=[-v[0], 1.0, 2.0, 2.0, t[0] + 0.5, t[-1] - 0.5],
                         bounds=([-v.max() - 1, 0.2, 0.02, 0.02, t[0] - 1, t[0]],
                                 [-v.min() + 1, 3.0, JERK_BOUND, JERK_BOUND, t[-1], t[-1] + 1]),
                         maxfev=20000)[0]
    except (RuntimeError, ValueError):
        return None


def slowdown_jerks(names: list[str]) -> tuple[float, float, float, int]:
    """Firm braking level, and median onset and release jerks of the slowdowns that reach it."""
    ps = pieces(names)
    best, _, group = groups(np.array([p["rate"] for p in ps]))
    decel = float(group_means(best)[-2])              # below the emergency level
    firm = [p for p, g in zip(ps, group) if g == best.n_components - 2]
    fits = []
    for p in firm:
        ego = load_scenario(p["name"], split_of(p["name"])).recorded_ego
        start = max([r for r in reactions(ego) if r <= p["t0"]], default=p["t0"])
        a = acceleration(ego)
        after = np.flatnonzero((ego.t > p["t0"]) & (a > LET_GO_MPS2))
        end = min(ego.t[after[0]] + RELEASED_S if len(after) else np.inf, start + UP_TO_S)
        keep = (ego.t >= start - BEFORE_S) & (ego.t <= end)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = fit_braking(ego.t[keep], ego.speed[keep])
        if f is not None:
            fits.append(f[2:4])
    onset, release = np.median(np.array(fits), axis=0)
    return decel, float(onset), float(release), len(fits)


def episode(name: str) -> dict | None:
    """Window around the interaction and the first recorded reaction in it (None: none)."""
    run = replay(name)
    ego, agents = run.scenario.recorded_ego, run.scenario.agents
    moving = ego.t[np.argmax(ego.speed > 0.5)] + 1.0
    soft = [r for r in reactions(ego) if r > moving]
    hard = ego.t[(acceleration(ego) < HARD_MPS2) & (ego.t > moving)]
    if len(hard):
        ref = next((s for s in soft if hard[0] - LEAD_S <= s <= hard[0]), hard[0])
    else:
        closest = []
        for agent in agents:
            tr = agent.track
            d = np.hypot(tr.x - np.interp(tr.t, ego.t, ego.x), tr.y - np.interp(tr.t, ego.t, ego.y))
            ok = (tr.t > moving) & (tr.t < ego.t[-1])
            if ok.any():
                closest.append((d[ok].min(), float(tr.t[ok][np.argmin(d[ok])])))
        if not closest:
            return None
        ref = min(closest)[1]
    start = ref - LEAD_S
    frames = [f for f in run.frames if start <= f.state.t <= start + WINDOW_S]
    rec = [r for r in soft if start <= r <= start + WINDOW_S]
    return dict(name=name, frames=frames, onset=rec[0] if rec else None)


def predicted(ep: dict, outer: OuterArea, corridor: SafetyCorridor) -> float | None:
    for f in ep["frames"]:
        if (outer.occupied(f.state, f.curvature, f.seen, None)
                or corridor.occupied(f.state, f.curvature, f.seen)):
            return f.state.t
    return None


def error(rec: float | None, sim: float | None) -> float:
    if rec is None and sim is None:
        return 0.0
    if rec is None or sim is None:
        return MISS_S
    return abs(sim - rec)


def main() -> None:
    names = calibration_runs()
    decel, onset_jerk, release_jerk, n = slowdown_jerks(names)
    print(f"slowdown: {decel:.2f} m/s^2, onset jerk {onset_jerk:.2f}, release jerk "
          f"{release_jerk:.2f} m/s^3 ({n} slowdowns)")

    vehicle = load_params("vehicle")
    front = center_ahead_of_reference_m(vehicle) + vehicle["length_m"] / 2
    half = vehicle["width_m"] / 2
    params = load_params("outer_area")
    corridor = SafetyCorridor(load_params("safety_corridor"), half, vehicle["length_m"], front)
    eps = [e for e in (episode(n) for n in names if n.split("/")[0] in CATEGORIES) if e]
    path = Path(*(np.zeros(1) for _ in range(5)))
    scores = []
    for beside, behind in itertools.product(BESIDE_M, BEHIND_M):
        outer = OuterArea(path, params | dict(beside_m=float(beside), behind_m=float(behind)),
                          half, front)
        loss = float(np.mean([error(e["onset"], predicted(e, outer, corridor)) for e in eps]))
        scores.append((loss, float(beside), float(behind)))
    loss, beside, behind = min(scores)
    print(f"outer area: beside {beside} m, behind {behind} m, mean onset error {loss:.2f} s "
          f"({len(eps)} episodes)")

    write_params("outer_area",
                 dict(beside_m=beside, behind_m=behind, decel_mps2=round(decel, 2),
                      onset_jerk_mps3=round(onset_jerk, 2), release_jerk_mps3=round(release_jerk, 2)),
                 {"beside_m, behind_m": f"open-loop replay on {len(eps)} episodes, mean onset "
                                        f"error {loss:.2f} s",
                  "decel_mps2": "firm braking level (Gaussian mixture on braking pieces)",
                  "onset_jerk_mps3, release_jerk_mps3": f"ramp fits on {n} slowdowns"})


if __name__ == "__main__":
    main()
