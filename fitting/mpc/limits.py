"""MPC bounds from the data: acceleration limits (percentiles of the logged acceleration over
WINDOW_S) and the largest recorded steering-angle rate."""
import numpy as np

from common.params import load_params
from shuttle_sim.world.scenario import load_scenario, split_of, usable

WINDOW_S = 1.0
MIN_SPEED_MPS = 1.5         # steering angle from yaw rate above this speed
ACCEL_PERCENTILE = 99.9


def _mean(t: np.ndarray, x: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moving mean over WINDOW_S, and where its whole window is valid."""
    n = max(1, int(round(WINDOW_S / float(np.median(np.diff(t))))))
    kernel = np.ones(n) / n
    return (np.convolve(np.where(valid, x, 0.0), kernel, "same"),
            np.convolve(valid.astype(float), kernel, "same") > 1 - 1e-9)


def limits(split: str = "calibration") -> dict[str, float]:
    wheelbase = load_params("vehicle")["wheelbase_m"]
    accels, rates = [], []
    for name in usable(split):
        ego = load_scenario(name, split_of(name)).recorded_ego
        if ego.accel is not None:
            a, ok = _mean(ego.t, ego.accel, np.isfinite(ego.accel))
            accels.append(a[ok])
        if ego.yaw_rate is not None:
            moving = (ego.speed > MIN_SPEED_MPS) & np.isfinite(ego.yaw_rate)
            kappa = np.where(moving, ego.yaw_rate, 0.0) / np.maximum(ego.speed, MIN_SPEED_MPS)
            steer, ok = _mean(ego.t, np.degrees(np.arctan(wheelbase * kappa)), moving)
            rates.append(np.abs(np.gradient(steer, ego.t))[ok])
    a = np.concatenate(accels)
    return {"max_accel_mps2": float(np.percentile(a, ACCEL_PERCENTILE)),
            "min_accel_mps2": float(np.percentile(a, 100 - ACCEL_PERCENTILE)),
            "max_steer_rate_dps": float(np.max(np.concatenate(rates)))}


if __name__ == "__main__":
    for key, value in limits().items():
        print(f"{key:20s} {value:.3f}")
