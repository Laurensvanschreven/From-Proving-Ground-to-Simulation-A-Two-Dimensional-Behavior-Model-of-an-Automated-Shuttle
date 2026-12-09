"""MPC weights, closed loop, from zero: differential evolution over the weights' ranges (BOUNDS,
searched in log10), then a Nelder-Mead polish from its best, on the mean loss over the cases
(fitting/mpc/cases.py), each term scaled by its tolerance (SCALES); the bounds fixed first."""
import datetime
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.signal import find_peaks

from common.geometry import project
from common.params import load_params
from fitting.mpc.cases import (RECOVERY_S, Case, cases, recovery_cases, reference,
                               simulate)
from fitting.mpc.limits import limits
from shuttle_sim.config import SimConfig
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.world.map import load_map

# each weight's range: the deviation that costs 1, from 0.1 to 10 times its plausible size
BOUNDS = {"lateral_scale_m": (0.01, 1.0), "heading_scale_rad": (0.005, 0.5),
          "speed_scale_mps": (0.01, 1.0), "accel_scale_mps2": (0.1, 10.0),
          "steer_scale_rad": (0.01, 1.0), "accel_change_scale_mps2": (0.01, 1.0),
          "steer_change_scale_rad": (0.05, 5.0)}
WEIGHTS = tuple(BOUNDS)
DE = dict(popsize=8, maxiter=8, tol=1e-3, seed=0, init="latinhypercube", polish=False,
          updating="deferred")
NM_MAXFEV = 80
SCALES = {"lateral_rms": 0.10, "lateral_max": 0.20, "speed_rms": 0.10, "extrema": 0.10,
          "overshoot": 0.10, "stop": 0.20}
RECOVERY_SCALES = {"settle": 4.0, "far_side": 0.15}
REQUIREMENTS = {"lateral_max": 0.10, "speed_rms": 0.10, "stop": 0.20, "settle": 4.0,
                "far_side": 0.15}
SETTLED_M, SETTLED_DEG = 0.05, 1.0
EXTREMUM_PROMINENCE_MPS = 0.3   # a peak or dip of the reference at least this deep
EXTREMUM_WINDOW_M = 5.0         # ... is matched with the simulated one within this distance
WINDOW_M = 5.0                  # the lateral error: the path searched this far around the
                                # progress station
_cases: list[Case] = []          # the drives, then the recovery cases


def all_cases() -> list[Case]:
    drives = cases(build_lane_graph(load_map()))
    return drives + recovery_cases(drives)


def _init() -> None:
    _cases[:] = all_cases()


def _lateral(case: Case, sim: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed distance to the path (left +), heading error, and distance along it, per update."""
    line = np.column_stack([case.path.x, case.path.y])
    side, heading, along = [], [], []
    for x, y, yaw, s in zip(sim["x"], sim["y"], sim["yaw"], sim["s"]):
        _, at, _ = project(line, np.array([x, y]), s - WINDOW_M, s + WINDOW_M)
        i = min(np.searchsorted(case.path.s, at), len(case.path.s) - 1)
        hx, hy = np.cos(case.path.yaw[i]), np.sin(case.path.yaw[i])
        px, py = np.interp(at, case.path.s, case.path.x), np.interp(at, case.path.s, case.path.y)
        side.append(-hy * (x - px) + hx * (y - py))
        heading.append((yaw - case.path.yaw[i] + np.pi) % (2 * np.pi) - np.pi)
        along.append(at)
    return np.array(side), np.array(heading), np.array(along)


def recovery_errors(case: Case, sim: dict) -> dict[str, float]:
    """Time until the shuttle stays within SETTLED_M and SETTLED_DEG of the path, and the largest
    distance on the other side of the path from where it started."""
    side, heading, _ = _lateral(case, sim)
    within = (np.abs(side) < SETTLED_M) & (np.abs(np.degrees(heading)) < SETTLED_DEG)
    outside = np.flatnonzero(~within)
    settle = float(sim["t"][outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(
        within) else (RECOVERY_S if len(outside) else 0.0)
    start_side = np.sign(side[np.argmax(np.abs(side) > 1e-6)]) if np.any(side) else 1.0
    if start_side == 0:
        start_side = np.sign(heading[0]) or 1.0
    far = side[np.sign(side) == -start_side]
    return {"settle": settle, "far_side": float(np.max(np.abs(far))) if len(far) else 0.0}


def errors(case: Case, sim: dict, period_s: float) -> dict[str, float]:
    """The tracking errors of one case (the loss terms, unscaled). Speeds are compared at the same
    place: the reference's speed where the simulated shuttle is, so a late launch counts while it
    lasts and not again at every later braking."""
    side, _, along = _lateral(case, sim)
    side = np.abs(side)
    v_sim = sim["speed"]
    ref = np.r_[0.0, reference(case, period_s, len(v_sim) - 1)]
    s_ref = np.r_[0.0, np.cumsum((ref[1:] + ref[:-1]) / 2) * period_s]
    keep = np.r_[True, np.diff(s_ref) > 1e-9]
    s_ref, ref = s_ref[keep], ref[keep]
    v_ref = np.interp(along, s_ref, ref)
    extrema = []
    for sign in (1, -1):
        peaks, _ = find_peaks(sign * ref, prominence=EXTREMUM_PROMINENCE_MPS)
        for k in peaks:
            near = v_sim[np.abs(along - s_ref[k]) <= EXTREMUM_WINDOW_M]
            if len(near):
                extrema.append(abs(ref[k] - (near.max() if sign > 0 else near.min())))
    limit = np.interp(along, case.path.s, case.profile)
    return {"lateral_rms": float(np.sqrt(np.mean(side ** 2))), "lateral_max": float(side.max()),
            "speed_rms": float(np.sqrt(np.mean((v_sim - v_ref) ** 2))),
            "extrema": float(np.mean(extrema)) if extrema else 0.0,
            "overshoot": float(max(np.max(v_sim - limit), 0.0)),
            "stop": float(abs(along[-1] - s_ref[-1]))}


def case_loss(e: dict[str, float]) -> float:
    scales = RECOVERY_SCALES if "settle" in e else SCALES
    return sum(e[k] / scales[k] for k in scales)


def _job(job) -> dict[str, float]:
    i, params = job
    if not _cases:
        _init()
    case = _cases[i]
    if " recovery " in case.name:
        return recovery_errors(case, simulate(case, params, seed=i,
                                              duration_s=RECOVERY_S))
    period = 1.0 / SimConfig().rates.control_hz
    return errors(case, simulate(case, params, seed=i), period)


def evaluate(pool, n_cases: int, params: dict) -> list[dict[str, float]]:
    return list(pool.map(_job, [(i, params) for i in range(n_cases)]))


def mean_loss(per_case: list[dict[str, float]]) -> float:
    """The mean over the drives plus the mean over the recovery cases."""
    drives = [case_loss(e) for e in per_case if "settle" not in e]
    recoveries = [case_loss(e) for e in per_case if "settle" in e]
    return float(np.mean(drives) + (np.mean(recoveries) if recoveries else 0.0))


def fit(workers: int = 8) -> dict:
    """The bounds, then the weights: parameters, loss, every evaluation, errors per case."""
    fixed = {k: v for k, v in load_params("mpc").items() if k not in WEIGHTS} | limits()
    names = [c.name for c in all_cases()]
    n = len(names)
    lo, hi = np.log10([BOUNDS[k][0] for k in WEIGHTS]), np.log10([BOUNDS[k][1] for k in WEIGHTS])
    trace = []

    def params_of(x) -> dict:
        return fixed | {k: float(10 ** v) for k, v in zip(WEIGHTS, np.clip(x, lo, hi))}

    with ProcessPoolExecutor(workers, initializer=_init) as pool:
        def loss(x) -> float:
            value = mean_loss(evaluate(pool, n, params_of(x)))
            trace.append((params_of(x), value))
            return value

        def generation(intermediate_result) -> None:
            print(f"  generation: best loss {intermediate_result.fun:.3f} "
                  f"({len(trace)} evaluations)")

        de = differential_evolution(loss, list(zip(lo, hi)), callback=generation, **DE)
        print(f"differential evolution: loss {de.fun:.3f}")
        nm = minimize(loss, de.x, method="Nelder-Mead", bounds=list(zip(lo, hi)),
                      options={"maxfev": NM_MAXFEV, "xatol": 1e-3, "fatol": 1e-3})
        x, best = (nm.x, nm.fun) if nm.fun < de.fun else (de.x, de.fun)
        print(f"Nelder-Mead: loss {nm.fun:.3f}")
        params = params_of(x)
        per_case = evaluate(pool, n, params)
    return {"params": params, "loss": float(best), "trace": trace, "per_case": per_case,
            "names": names, "evaluations": len(trace), "date": str(datetime.date.today())}


def requirements_met(e: dict[str, float]) -> bool:
    return all(e[k] <= v for k, v in REQUIREMENTS.items() if k in e)
