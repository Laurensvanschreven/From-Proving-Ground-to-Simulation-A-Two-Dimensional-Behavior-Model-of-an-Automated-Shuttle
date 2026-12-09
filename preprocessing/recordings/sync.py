"""Where a recorded drive starts (launch) and ends (first real stop)."""
import dataclasses

import numpy as np

from common.scenario import Track

STILL_MPS = 0.05        # at rest: below the logged speed's noise when parked
MOVING_MPS = 0.3
DEPARTED_MPS = 0.8      # a real launch reaches this (a creep tops out near 0.5) ...
SUSTAINED_S = 3.0       # ... within this, without falling back to rest
RAMP_S = 2.0            # the ramp's first seconds, fitted by a straight line
RAMP_TOP = 0.9          # ... below this share of the cruise speed
MIN_RISE = 0.15         # ... rising by at least this share of it, else no ramp is visible
MAX_GAP_S = 2.0         # at most this much drive filled in before the recording
SETTLE_MPS = 0.3        # a settle before the stop stays below this ...
SETTLE_S = 2.0          # ... for at most this long
RESTART_S = 10.0        # driving off again within this after a stop: the drive goes on
DIRECTION_S = 2.0       # ... forwards: the displacement along the heading over this after it
GAP_S = 0.5             # no samples for longer than this: a gap
MAX_ONSET_S = 2.0       # the motion starts at most this long before the launch
SHAPE_AFTER_S = 3.0     # the launch shape fitted up to this long after the launch
ONSET_S = 0.43          # where the acceleration is not logged before the launch: the motion


def launch(t: np.ndarray, v: np.ndarray) -> tuple[float, bool] | None:
    """(time of launch, whether it was extrapolated), or None when it cannot be told."""
    for k in np.flatnonzero(v > MOVING_MPS):
        ahead = v[(t >= t[k]) & (t < t[k] + SUSTAINED_S)]
        if ahead.min() > STILL_MPS and ahead.max() >= DEPARTED_MPS:
            break
    else:
        return None
    still = np.flatnonzero(v[:k] <= STILL_MPS)
    if len(still):
        i = still[-1]                     # the crossing of STILL_MPS, between two samples
        return float(np.interp(STILL_MPS, v[i:i + 2], t[i:i + 2])), False
    cruise = np.percentile(v[t < t[0] + 30.0], 90)
    ramp = (t <= t[0] + RAMP_S) & (v <= RAMP_TOP * cruise)
    if ramp.sum() < 3 or np.ptp(v[ramp]) < MIN_RISE * cruise:
        return None
    slope, intercept = np.polyfit(t[ramp], v[ramp], 1)
    if slope <= 0 or t[0] + intercept / slope > MAX_GAP_S:
        return None
    return float(-intercept / slope), True


def launch_shape(t: np.ndarray, start: float, jerk: float, rate: float):
    """(speed, acceleration) of a launch: at rest until `start`, then the acceleration rising at
    `jerk` to `rate`, held. The speed profile launches the same way (fitting/speed_profile)."""
    tt = np.clip(t - start, 0.0, None)
    t_up = rate / jerk
    accel = np.minimum(jerk * tt, rate)
    speed = np.where(tt < t_up, 0.5 * jerk * tt ** 2, 0.5 * rate * t_up + rate * (tt - t_up))
    return speed, accel


def motion_start(t: np.ndarray, v: np.ndarray, accel: np.ndarray | None,
                 t_launch: float) -> tuple[float, bool]:
    """(motion start, whether estimated): fitted launch shape where the acceleration is
    logged early enough, else ONSET_S before the launch."""
    from scipy.optimize import least_squares
    if accel is not None:
        ok = np.isfinite(accel) & (t >= t_launch - MAX_ONSET_S) & (t <= t_launch + SHAPE_AFTER_S)
        if ok.sum() > 20 and t[ok][0] <= t_launch - 1.0:
            tt, vv, aa = t[ok], v[ok], accel[ok]

            def residual(p):
                speed, acc = launch_shape(tt, p[0], p[1], p[2])
                return np.r_[(speed - vv) / 0.05, (acc - aa) / 0.1]

            fit = least_squares(residual, x0=[t_launch - 0.3, 0.8, 0.48],
                                bounds=([t_launch - MAX_ONSET_S, 0.05, 0.2],
                                        [t_launch, 20.0, 0.8]))
            return float(fit.x[0]), False
    return t_launch - ONSET_S, True


def first_stop(t: np.ndarray, v: np.ndarray, after: float) -> float | None:
    """Time of the first return to rest after `after`, or None if the shuttle never stops."""
    moving = np.flatnonzero((t > after) & (v > STILL_MPS))
    if not len(moving):
        return None
    rest = np.flatnonzero(v[moving[0]:] <= STILL_MPS)
    if not len(rest):
        return None
    k = moving[0] + rest[0]
    j = k
    while j > 0 and v[j - 1] <= SETTLE_MPS and t[k] - t[j - 1] <= SETTLE_S:
        j -= 1
    rises = np.flatnonzero(np.diff(v[j:k + 1]) > 0)
    if len(rises):                        # a brake-release bump: the bottom of the first dip
        return float(t[j + rises[0]])
    return float(np.interp(STILL_MPS, v[k - 1:k + 1][::-1], t[k - 1:k + 1][::-1]))


def drive_end(track: Track, after: float) -> float | None:
    """The end of the drive launched at `after`: its first stop, or, while the shuttle drives off
    again forwards within RESTART_S, the stop after that; None if the recording ends while
    driving."""
    t, v = track.t, track.speed
    stop = first_stop(t, v, after)
    while stop is not None:
        rest = t >= stop
        again = launch(t[rest], v[rest])
        if again is None or again[1] or again[0] - stop > RESTART_S:
            return stop
        t0, t1 = again[0], again[0] + DIRECTION_S
        dx = np.interp(t1, t, track.x) - np.interp(t0, t, track.x)
        dy = np.interp(t1, t, track.y) - np.interp(t0, t, track.y)
        yaw = np.interp(t0, t, track.yaw)
        if dx * np.cos(yaw) + dy * np.sin(yaw) <= 0:
            return stop
        stop = first_stop(t, v, again[0])
    return None


STATIC_MPS, STATIC_M = 0.3, 1.0     # standing still: below this speed, within this of one place


def parked(parts: list[Track], t0: float, t1: float) -> Track | None:
    """For a static scenario: one standing track where the vehicle stands still longest."""
    if not parts:
        return None
    best = None
    for p in parts:
        still = p.speed < STATIC_MPS
        k = 0
        while k < len(p.t):
            if not still[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(p.t) and still[j + 1] and np.hypot(p.x[j + 1] - p.x[k],
                                                                  p.y[j + 1] - p.y[k]) <= STATIC_M:
                j += 1
            if best is None or p.t[j] - p.t[k] > best[0]:
                best = (p.t[j] - p.t[k], float(np.median(p.x[k:j + 1])),
                        float(np.median(p.y[k:j + 1])), float(np.median(np.unwrap(p.yaw[k:j + 1]))))
            k = j + 1
    if best is None:
        return None
    t = np.arange(t0, t1 + 0.05, 0.05)
    n = len(t)
    return Track(t=t, x=np.full(n, best[1]), y=np.full(n, best[2]), yaw=np.full(n, best[3]),
                 speed=np.zeros(n))


def split_at_gaps(track: Track) -> list[Track]:
    """The track's parts between its gaps (no samples for more than GAP_S)."""
    edges = np.r_[0, np.flatnonzero(np.diff(track.t) > GAP_S) + 1, len(track.t)]
    return [track.subset(slice(a, b)) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 2]


def fill_launch(track: Track, t_launch: float) -> Track:
    """The track with samples from `t_launch` to its first one prepended: speed rising linearly
    from zero, positions back along the first heading."""
    gap = track.t[0] - t_launch
    dt = float(np.median(np.diff(track.t)))
    t = np.arange(t_launch, track.t[0] - dt / 2, dt)
    v = track.speed[0] * (t - t_launch) / gap
    back = track.speed[0] * (gap ** 2 - (t - t_launch) ** 2) / (2 * gap)   # still to drive
    yaw = np.full(len(t), track.yaw[0])
    accel = None if track.accel is None else np.r_[np.full(len(t), track.speed[0] / gap),
                                                   track.accel]

    def held(values):                       # altitude and pitch: the first logged value
        return None if values is None else np.r_[np.full(len(t), values[0]), values]

    def zero(values):                       # slip angle and yaw rate: straight ahead
        return None if values is None else np.r_[np.zeros(len(t)), values]

    return Track(np.r_[t, track.t], np.r_[track.x[0] - back * np.cos(yaw), track.x],
                 np.r_[track.y[0] - back * np.sin(yaw), track.y], np.r_[yaw, track.yaw],
                 np.r_[v, track.speed], accel, held(track.altitude), held(track.pitch),
                 zero(track.slip), zero(track.yaw_rate))


def cut(track: Track, t_from: float, t_to: float = np.inf) -> Track:
    """The part of the track between two times, with its time from `t_from`."""
    part = track.subset((track.t >= t_from) & (track.t <= t_to))
    return dataclasses.replace(part, t=part.t - t_from)
