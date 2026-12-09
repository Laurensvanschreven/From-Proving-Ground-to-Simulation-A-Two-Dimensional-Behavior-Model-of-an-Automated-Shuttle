"""Fit car following: python -m fitting.following

From the data: the lower edge of the recorded gap against speed, Gipps' stopping distance
d + v^2 / (2 b), by a quantile fit on every moment with a leader up to V_FIT.

Gipps 1981, Transp. Res. B 15(2), doi:10.1016/0191-2615(81)90037-0."""
import numpy as np
from scipy.optimize import minimize

from fitting.following.samples import moments
from fitting.write import write_params

EDGE_Q = 0.05
V_FIT = 3.0


def quantile_fit(f, x0: list[float], y: np.ndarray, q_level: float = EDGE_Q) -> np.ndarray:
    """Parameters of f at the q_level quantile of y (pinball loss)."""
    def pinball(q):
        r = y - f(q)
        return np.mean(np.maximum(q_level * r, (q_level - 1) * r))
    return minimize(pinball, x0, method="Nelder-Mead",
                    options=dict(maxiter=20000, xatol=1e-6, fatol=1e-9)).x


def gipps(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return q[0] + v ** 2 / (2 * q[1])


def main() -> None:
    v, g, _ = moments()
    fit = v <= V_FIT
    d, b = quantile_fit(lambda q: gipps(q, v[fit]), [2.0, 0.3], g[fit])
    print(f"{len(v)} moments with a leader: min gap {d:.2f} m, decel {b:.3f} m/s^2")
    write_params("following", dict(min_gap_m=round(float(d), 2), decel_mps2=round(float(b), 3)),
                 {"min_gap_m, decel_mps2": f"{EDGE_Q:.0%} quantile fit of the gap against speed "
                                           f"on {len(v)} moments with a leader"})


if __name__ == "__main__":
    main()
