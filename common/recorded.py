"""Events in the recorded drives, shared by fitting and evaluation."""
import numpy as np

from common.geometry import arclength, cut, project
from common.scenario import Track

EMERGENCY_MPS2 = 3.0        # an emergency brake reaches this deceleration
ONSET_MPS2 = 2.0            # its onset: where the deceleration passes this
REACTION_MPS2 = -0.3        # a reaction: the smoothed acceleration below this
LEVEL_MPS2 = -0.05          # dated back to where it was still level
SMOOTH_S = 0.3


def acceleration(ego: Track) -> np.ndarray:
    """Logged acceleration, or the speed's slope where none is logged."""
    a = ego.accel if ego.accel is not None else np.gradient(ego.speed, ego.t)
    return np.where(np.isfinite(a), a, 0.0)


def smooth(t: np.ndarray, a: np.ndarray, window_s: float = SMOOTH_S) -> np.ndarray:
    n = max(1, int(round(window_s / float(np.median(np.diff(t))))))
    return np.convolve(a, np.ones(n) / n, "same")


def emergency_onset(ego: Track, t_end: float | None = None) -> float | None:
    """Onset of the recorded emergency brake up to t_end, or None."""
    t, a = ego.t, acceleration(ego)
    if t_end is not None:
        t, a = t[t <= t_end], a[t <= t_end]
    peak = int(np.argmin(a))
    if a[peak] > -EMERGENCY_MPS2:
        return None
    before = np.flatnonzero(a[:peak + 1] > -ONSET_MPS2)
    return float(t[min(before[-1] + 1, peak)]) if len(before) else float(t[0])


def reactions(ego: Track) -> list[float]:
    """Start of every braking reaction: smoothed acceleration below REACTION_MPS2, dated back to
    where it was still level."""
    t = ego.t
    a = smooth(t, acceleration(ego))
    below = a < REACTION_MPS2
    out, i = [], 0
    while i < len(a):
        if below[i]:
            k = i
            while k > 0 and a[k - 1] < LEVEL_MPS2:
                k -= 1
            out.append(float(t[k]))
            while i < len(a) and below[i]:
                i += 1
        i += 1
    return out


PAST_GOAL_M = 2.0           # a drive going on past the goal further than this is cut there


def to_goal(scenario, behind_m: float) -> tuple[np.ndarray, int]:
    """The recorded drive at the reference point (behind_m behind the GPS point) up to the goal,
    and the number of samples kept."""
    ego = scenario.recorded_ego
    xy = np.column_stack([ego.x - behind_m * np.cos(ego.yaw), ego.y - behind_m * np.sin(ego.yaw)])
    _, s_goal, _ = project(xy, np.array([scenario.goal.x, scenario.goal.y]))
    s = arclength(xy)
    if s[-1] - s_goal <= PAST_GOAL_M:
        return xy, len(xy)
    n = max(int(np.searchsorted(s, arclength(cut(xy, 0.0, s_goal))[-1], side="right")), 2)
    return xy[:n], n
