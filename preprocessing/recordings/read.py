"""Read one raw recording: the shuttle and the other vehicle (its GPS, or the shuttle's range
measurement where GPS is missing), on one clock."""
import math
import os

import numpy as np
import pandas as pd

from common.scenario import Track
from preprocessing.projection import wgs84_to_local

RANGE = "Range Target 1 range"
RANGE_FORWARD_M = 3.139       # the ego's front to the other vehicle's rear, GPS point to GPS point
RANGE_LEFT_M = -0.014
FILL_GAP_S = 0.15             # GPS samples further apart than this: a gap, filled from the range
JOIN_M = 0.5                  # ... where the range joins the GPS on both sides within this
WINDOW_S = 0.5                # the speed and heading from range positions: over this window
MOVING_MPS = 0.5              # below this the heading from positions is noise: the last one held
VRU_PREFIXES = ("pedestrian", "cyclist")
SPARSE_S = 0.3                # target GPS samples this far apart (median): sparse
ALIGNED_M = 1.5               # aligned range samples further than this from the GPS: left out
VRU_CROSSING_OFFSET_M = (-2.31, 0.18)  # (forward, left) GPS minus range, crossing VRUs


def _region_start(df: pd.DataFrame, prefix: str) -> float | None:
    """The GPS time (seconds from midnight Sunday) at which the unit's region clock starts."""
    region, gps = f"{prefix}Time from start of region (s)", f"{prefix}Seconds from midnight Sunday ()"
    if not {region, gps} <= set(df.columns):
        return None
    both = df[[region, gps]].dropna()
    return float(np.median(both[gps] - both[region])) if len(both) else None


def _track(df: pd.DataFrame, prefix: str, clock: str | None = None) -> Track | None:
    """The unit's track; on the clock of the unit `clock` (its prefix) when given."""
    columns = [f"{prefix}{name}" for name in ("Time from start of region (s)", "Longitude (deg)",
                                              "Latitude (deg)", "Heading (deg)",
                                              "Speed horizontal (m/s)")]
    if not set(columns) <= set(df.columns):
        return None
    complete = df[columns].dropna()
    t, lon, lat, heading, v = complete.to_numpy().T
    if clock is not None:
        own, theirs = _region_start(df, prefix), _region_start(df, clock)
        if own is not None and theirs is not None:
            t = t + (own - theirs)
    def logged(name: str) -> np.ndarray | None:
        """A column the unit may have logged, at the same samples, or None."""
        column = f"{prefix}{name}"
        if column not in df.columns or not df[column].notna().any():
            return None
        return df.loc[complete.index, column].to_numpy(float)

    accel = logged("Acceleration forward (m/s²)")
    altitude, pitch = logged("Altitude (m)"), logged("Pitch (deg)")
    # slip angle and yaw rate as logged clockwise (heading convention), turned anticlockwise
    slip, yaw_rate = logged("Slip angle (deg)"), logged("Angular rate down (deg/s)")
    keep = t > np.r_[-np.inf, np.maximum.accumulate(t)[:-1]]
    if keep.sum() < 2:
        return None
    x, y = wgs84_to_local(lon[keep], lat[keep])
    yaw = np.unwrap(np.radians(90.0 - heading[keep]))
    return Track(t[keep], x, y, yaw, v[keep], None if accel is None else accel[keep],
                 None if altitude is None else altitude[keep],
                 None if pitch is None else np.radians(pitch[keep]),
                 None if slip is None else -np.radians(slip[keep]),
                 None if yaw_rate is None else -np.radians(yaw_rate[keep]))


def _range_track(df: pd.DataFrame) -> Track | None:
    """The other vehicle from the ego's range measurement, at the ego's samples where it is
    logged."""
    columns = ["VUT Time from start of region (s)", "VUT Longitude (deg)", "VUT Latitude (deg)",
               "VUT Heading (deg)", f"{RANGE} forward (m)", f"{RANGE} lateral (m)"]
    if not set(columns) <= set(df.columns):
        return None
    t, lon, lat, heading, forward, lateral = df[columns].dropna().to_numpy().T
    keep = t > np.r_[-np.inf, np.maximum.accumulate(t)[:-1]]
    if keep.sum() < 5:
        return None
    t, lon, lat, heading, forward, lateral = (a[keep] for a in (t, lon, lat, heading, forward,
                                                                 lateral))
    ex, ey = wgs84_to_local(lon, lat)
    yaw = np.radians(90.0 - heading)
    ahead, left = forward + RANGE_FORWARD_M, -lateral + RANGE_LEFT_M
    x = ex + ahead * np.cos(yaw) - left * np.sin(yaw)
    y = ey + ahead * np.sin(yaw) + left * np.cos(yaw)
    smoothed = smooth(Track(t, x, y, np.zeros(len(t)), np.zeros(len(t))), WINDOW_S)
    vx, vy = np.gradient(smoothed.x, t), np.gradient(smoothed.y, t)
    speed = np.hypot(vx, vy)
    direction = np.arctan2(vy, vx)
    for k in range(1, len(t)):                   # hold the heading while barely moving
        if speed[k] < MOVING_MPS:
            direction[k] = direction[k - 1]
    return Track(t, x, y, np.unwrap(direction), speed)


def _fill(gps: Track | None, ranged: Track | None) -> Track | None:
    """The GPS track, with the range samples where it has a gap (or no GPS at all)."""
    if gps is None or ranged is None:
        return gps if gps is not None else ranged
    i = np.clip(np.searchsorted(gps.t, ranged.t), 1, len(gps.t) - 1)
    near = np.minimum(np.abs(ranged.t - gps.t[i - 1]), np.abs(ranged.t - gps.t[i])) <= FILL_GAP_S
    # keep a range-filled stretch only where GPS joins it on both sides
    k = 0
    while k < len(near):
        if near[k]:
            k += 1
            continue
        j = k
        while j < len(near) and not near[j]:
            j += 1
        for at, side in ((k, -1), (j - 1, +1)):
            g = int(np.clip(np.searchsorted(gps.t, ranged.t[at]) + (side if side < 0 else 0), 0,
                            len(gps.t) - 1))
            jump = math.hypot(ranged.x[at] - gps.x[g], ranged.y[at] - gps.y[g])
            if jump > gps.speed[g] * abs(ranged.t[at] - gps.t[g]) + JOIN_M:
                near[k:j] = True                  # not trusted: left out (the gap stays)
        k = j
    if near.all():
        return gps
    order = np.argsort(np.r_[gps.t, ranged.t[~near]])

    def merged(a, b):
        return np.r_[a, b[~near]][order]

    accel = None if gps.accel is None else merged(gps.accel, np.full(len(ranged.t), np.nan))
    return Track(merged(gps.t, ranged.t), merged(gps.x, ranged.x), merged(gps.y, ranged.y),
                 np.unwrap(merged(gps.yaw, ranged.yaw)), merged(gps.speed, ranged.speed), accel)


def _shifted(ranged: Track, ego: Track, forward: float, left: float) -> Track:
    """The range track moved by (forward, left) in the ego's frame at each sample."""
    yaw = np.interp(ranged.t, ego.t, np.unwrap(ego.yaw))
    x = ranged.x + forward * np.cos(yaw) - left * np.sin(yaw)
    y = ranged.y + forward * np.sin(yaw) + left * np.cos(yaw)
    return Track(ranged.t, x, y, ranged.yaw, ranged.speed)


def _aligned(gps: Track, ranged: Track, ego: Track) -> Track | None:
    """The range moved onto the sparse GPS by the run's median offset (ego frame), the samples
    further than ALIGNED_M from the GPS (interpolated) left out."""
    t = gps.t[(gps.t >= max(ranged.t[0], ego.t[0])) & (gps.t <= min(ranged.t[-1], ego.t[-1]))]
    if len(t) < 3:
        return None
    dx = gps.x[np.searchsorted(gps.t, t)] - np.interp(t, ranged.t, ranged.x)
    dy = gps.y[np.searchsorted(gps.t, t)] - np.interp(t, ranged.t, ranged.y)
    yaw = np.interp(t, ego.t, np.unwrap(ego.yaw))
    forward = dx * np.cos(yaw) + dy * np.sin(yaw)
    left = -dx * np.sin(yaw) + dy * np.cos(yaw)
    close = np.hypot(dx, dy) < 10.0                       # the range's wild jumps left out
    if close.sum() < 3:
        return None
    moved = _shifted(ranged, ego, float(np.median(forward[close])), float(np.median(left[close])))
    inside = (moved.t >= gps.t[0]) & (moved.t <= gps.t[-1])
    off = np.hypot(moved.x - np.interp(moved.t, gps.t, gps.x),
                   moved.y - np.interp(moved.t, gps.t, gps.y))
    keep = ~inside | (off <= ALIGNED_M)
    if keep.sum() < 5:
        return None
    return Track(moved.t[keep], moved.x[keep], moved.y[keep], moved.yaw[keep], moved.speed[keep])


def read_recording(csv_path: str) -> tuple[Track, Track | None, str | None]:
    """(ego, other road user or None, where it comes from: "gps", "range", "gps+range",
    "range on gps" (a VRU's range moved onto its sparse GPS) or None). A few recordings with
    only one vehicle name its columns without the "VUT " prefix."""
    df = pd.read_csv(csv_path, low_memory=False)
    ego_prefix = "VUT " if _track(df, "VUT ") is not None else ""
    ego = _track(df, ego_prefix)
    if ego is None:
        raise ValueError(f"{csv_path}: no ego track")
    gps, ranged = _track(df, "Target ", clock=ego_prefix), _range_track(df)
    category = os.path.basename(os.path.dirname(csv_path))
    if category.startswith(VRU_PREFIXES) and ranged is not None:
        sparse = gps is not None and (np.median(np.diff(gps.t)) > SPARSE_S
                                      or len(gps.t) < 0.5 * len(ranged.t))
        if sparse:
            aligned = _aligned(gps, ranged, ego)
            if aligned is not None:
                return ego, aligned, "range on gps"
        if gps is None and "crossing" in category:
            return ego, _shifted(ranged, ego, *VRU_CROSSING_OFFSET_M), "range"
    other = _fill(gps, ranged)
    source = (None if other is None else "range" if gps is None
              else "gps" if other is gps else "gps+range")
    return ego, other, source


def smooth(track: Track, window_s: float) -> Track:
    """Centered moving average over `window_s` of position and speed; the window shrinks at the
    ends instead of padding. Heading, acceleration, altitude, pitch, slip angle and yaw rate are
    kept as logged."""
    n = max(1, int(round(window_s / float(np.median(np.diff(track.t))))) // 2 * 2 + 1)
    kernel = np.ones(n)
    count = np.convolve(np.ones(len(track.t)), kernel, "same")

    def mean(values):
        return np.convolve(values, kernel, "same") / count

    return Track(track.t, mean(track.x), mean(track.y), track.yaw, mean(track.speed), track.accel,
                 track.altitude, track.pitch, track.slip, track.yaw_rate)
