"""Braking levels: recorded braking cut into near-linear pieces, grouped by a Gaussian mixture on
their log deceleration (number of groups by BIC)."""
import numpy as np
from sklearn.mixture import GaussianMixture

from shuttle_sim.world.scenario import load_scenario, split_of

SMOOTH_S = 0.3
BRAKING_MPS2 = 0.15         # braking: deceleration beyond this
PIECE_TOL, PIECE_REL = 0.1, 0.15    # a piece grows while within max(tol, rel x mean) of its mean
PIECE_MIN_S = 0.5
MIN_RATE_MPS2 = 0.05
K_MAX = 8


def pieces(names: list[str]) -> list[dict]:
    """Near-linear braking pieces: start, time from it, speed lost, deceleration."""
    out = []
    for name in names:
        ego = load_scenario(name, split_of(name)).recorded_ego
        if ego.accel is None:
            continue
        ok = np.isfinite(ego.accel)
        t, v, a = ego.t[ok], ego.speed[ok], ego.accel[ok]
        n = max(int(round(SMOOTH_S / np.median(np.diff(t)))), 1)
        d = -np.convolve(a, np.ones(n) / n, mode="same")
        i = 0
        while i < len(t):
            if d[i] <= BRAKING_MPS2:
                i += 1
                continue
            j, total = i + 1, d[i]
            while j < len(t) and d[j] > BRAKING_MPS2:
                mean = total / (j - i)
                if abs(d[j] - mean) > max(PIECE_TOL, PIECE_REL * mean):
                    break
                total += d[j]
                j += 1
            if t[j - 1] - t[i] >= PIECE_MIN_S:
                tt, lost = t[i:j] - t[i], v[i] - v[i:j]
                rate = float(np.polyfit(tt, lost, 1)[0])
                if rate > MIN_RATE_MPS2:
                    out.append(dict(name=name, t0=float(t[i]), t=tt, lost=lost, rate=rate))
            i = j
    return out


def groups(rates: np.ndarray) -> tuple[GaussianMixture, np.ndarray, np.ndarray]:
    """Best mixture, BIC per number of groups, and each rate's group (by increasing mean)."""
    x = np.log(rates).reshape(-1, 1)
    fits = [GaussianMixture(k, n_init=10, random_state=0).fit(x) for k in range(1, K_MAX + 1)]
    bic = np.array([f.bic(x) for f in fits])
    best = fits[int(np.argmin(bic))]
    order = np.argsort(best.means_.ravel())
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return best, bic, rank[best.predict(x)]


def group_means(best: GaussianMixture) -> np.ndarray:
    """Mean deceleration of each group, increasing."""
    return np.sort(np.exp(best.means_.ravel()))
