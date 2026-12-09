"""Two-dimensional time-to-collision: both boxes move on at constant speed and heading until
they first overlap (Jiao 2023), checked every TTC_STEP_S up to TTC_CAP_S.

Jiao 2023, A fast calculation of two-dimensional Time-to-Collision, GitHub repository,
https://github.com/Yiru-Jiao/Two-Dimensional-Time-To-Collision."""
import math

import numpy as np

TTC_STEP_S = 0.05
TTC_CAP_S = 10.0


def boxes(x, y, yaw, length: float, width: float) -> np.ndarray:
    """(..., 4, 2) corners of boxes centered on (x, y)."""
    x, y, yaw = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float),
                                    np.asarray(yaw, float))
    half = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * (length / 2, width / 2)
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    px = x[..., None] + half[:, 0] * c - half[:, 1] * s
    py = y[..., None] + half[:, 0] * s + half[:, 1] * c
    return np.stack([px, py], axis=-1)


def overlapping(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Whether box pairs (n, 4, 2) overlap (separating axes)."""
    hit = np.ones(len(a), bool)
    for box in (a, b):
        for i in (0, 1):
            edge = box[:, i + 1] - box[:, i]
            axis = np.stack([-edge[:, 1], edge[:, 0]], axis=-1)[:, None, :]
            pa, pb = (a * axis).sum(-1), (b * axis).sum(-1)
            hit &= ~((pa.max(1) < pb.min(1)) | (pb.max(1) < pa.min(1)))
    return hit


def ttc(own: tuple, other: tuple) -> float:
    """TTC between two vehicles, each (x, y, yaw, speed, length, width); inf beyond the cap."""
    tau = np.arange(0.0, TTC_CAP_S + 1e-9, TTC_STEP_S)
    moving = [boxes(x + v * math.cos(yaw) * tau, y + v * math.sin(yaw) * tau,
                    np.full_like(tau, yaw), length, width)
              for x, y, yaw, v, length, width in (own, other)]
    hit = np.flatnonzero(overlapping(*moving))
    return float(tau[hit[0]]) if len(hit) else math.inf


def min_ttc(own: list[tuple], agents, own_size: tuple[float, float]) -> float:
    """Smallest TTC over a drive: `own` (t, x, y, yaw, speed) of the shuttle's center."""
    best = math.inf
    for t, x, y, yaw, v in own:
        for a in agents.at(t):
            p = a.pose
            best = min(best, ttc((x, y, yaw, v, *own_size),
                                 (p.x, p.y, p.yaw, a.speed, a.length_m, a.width_m)))
    return best
