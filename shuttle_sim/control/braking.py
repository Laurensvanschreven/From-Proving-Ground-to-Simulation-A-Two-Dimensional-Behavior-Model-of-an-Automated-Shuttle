"""Braking curves shared by the outer area and the junction check."""
import numpy as np

STEP_S = 0.01


def braking_curve(v0: float, a0: float, rate: float, onset_jerk: float, release_jerk: float,
                  v_end: float) -> tuple[np.ndarray, np.ndarray]:
    """(distance, speed) from v0 to v_end: deceleration builds up at onset_jerk to rate, holds,
    and is released at release_jerk."""
    v, decel, d = v0, -a0, 0.0
    dist, speed = [0.0], [v0]
    while v > v_end + 1e-3:
        if v - v_end <= decel ** 2 / (2 * release_jerk) and decel > 0:
            decel = max(decel - release_jerk * STEP_S, 1e-3)
        else:
            decel = min(decel + onset_jerk * STEP_S, rate)
        v_next = max(v - decel * STEP_S, v_end)
        d += 0.5 * (v + v_next) * STEP_S
        v = v_next
        dist.append(d)
        speed.append(v)
    return np.array(dist), np.array(speed)


def along(path_s: np.ndarray, s_m: float, dist: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """A curve laid along the path from the shuttle; its first speed behind, its last ahead."""
    return np.interp(path_s - s_m, dist, speed, left=speed[0], right=speed[-1])
