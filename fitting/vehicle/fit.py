"""Vehicle from the data: the point without side slip, from sin(beta) = e r / v + c on the
turning samples (Spentzas et al. 2001), with uncertainty over runs; and the steering limit.

Spentzas et al. 2001, Kinematics of four-wheel-steering vehicles, Forsch. Ingenieurwes. 66(5),
doi:10.1007/s100100100060."""
import math

import numpy as np

from shuttle_sim.world.scenario import load_scenario, split_of, usable

MIN_SPEED_MPS = 1.5        # slip angle meaningful above this speed
MIN_CURVATURE = 0.04       # turns only
MIN_SAMPLES = 20           # per run, for its own value
BOOTSTRAP = 2000           # resamples of whole runs
SEED = 0
STEER_PERCENTILE = 99.9
STEER_FROM_MPS = 1.0       # steering angle from yaw rate above this speed


def samples(split: str = "calibration") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{run: (curvature r / v, sin of the slip angle)} of the turning samples."""
    out = {}
    for name in usable(split):
        ego = load_scenario(name, split_of(name)).recorded_ego
        if ego.slip is None or ego.yaw_rate is None:
            continue
        v = np.maximum(ego.speed, 1e-3)
        kappa = ego.yaw_rate / v
        keep = ((ego.speed > MIN_SPEED_MPS) & (np.abs(kappa) > MIN_CURVATURE)
                & (np.abs(ego.slip) < math.pi / 2))
        if keep.any():
            out[name] = (kappa[keep], np.sin(ego.slip[keep]))
    return out


def line(kappa: np.ndarray, sin_beta: np.ndarray) -> tuple[float, float, float, float]:
    """Least squares sin(beta) = e kappa + c: e, its standard error, c, R^2."""
    (e, c), cov = np.polyfit(kappa, sin_beta, 1, cov=True)
    residual = sin_beta - (e * kappa + c)
    return float(e), float(math.sqrt(cov[0, 0])), float(c), float(1 - residual.var() / sin_beta.var())


def autocorrelation(runs: dict, e: float, c: float) -> float:
    """Lag-one autocorrelation of the residuals within the runs (consecutive samples only)."""
    pairs = []
    for k, s in runs.values():
        r = s - (e * k + c)
        pairs.append(np.column_stack([r[:-1], r[1:]]))
    a, b = np.vstack(pairs).T
    return float(np.corrcoef(a, b)[0, 1])


def bootstrap(runs: dict) -> np.ndarray:
    """The pooled e over BOOTSTRAP resamples of whole runs."""
    rng = np.random.default_rng(SEED)
    names = list(runs)
    out = []
    for _ in range(BOOTSTRAP):
        pick = rng.choice(len(names), len(names))
        k = np.concatenate([runs[names[i]][0] for i in pick])
        s = np.concatenate([runs[names[i]][1] for i in pick])
        out.append(np.polyfit(k, s, 1)[0])
    return np.array(out)


def fit(split: str = "calibration") -> dict:
    runs = samples(split)
    kappa = np.concatenate([k for k, _ in runs.values()])
    sin_beta = np.concatenate([s for _, s in runs.values()])
    e, se, c, r2 = line(kappa, sin_beta)
    rms = float(np.std(sin_beta - (e * kappa + c)))
    per_run = {name: line(k, s)[0] for name, (k, s) in runs.items() if len(k) >= MIN_SAMPLES}
    values = np.array(list(per_run.values()))
    boot = bootstrap(runs)
    return dict(e=e, se_samples=se, offset_deg=math.degrees(c), r2=r2, rms_deg=math.degrees(rms),
                n=len(kappa), n_runs=len(runs), runs=per_run,
                autocorrelation=autocorrelation(runs, e, c),
                run_sd=float(values.std(ddof=1)), se_runs=float(values.std(ddof=1)
                                                               / math.sqrt(len(values))),
                ci95=(float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
                se_bootstrap=float(boot.std(ddof=1)))


def steering_limit(wheelbase_m: float, split: str = "calibration") -> float:
    """STEER_PERCENTILE of the equivalent steering angle atan(L r / v) [deg]."""
    angles = []
    for name in usable(split):
        ego = load_scenario(name, split_of(name)).recorded_ego
        if ego.yaw_rate is None:
            continue
        moving = (ego.speed > STEER_FROM_MPS) & np.isfinite(ego.yaw_rate)
        angles.append(np.abs(np.arctan(wheelbase_m * ego.yaw_rate[moving] / ego.speed[moving])))
    return float(np.degrees(np.percentile(np.concatenate(angles), STEER_PERCENTILE)))
