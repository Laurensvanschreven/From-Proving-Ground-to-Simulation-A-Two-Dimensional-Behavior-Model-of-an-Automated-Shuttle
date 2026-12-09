"""Polylines and distance along them (arc length), shared by every part that works with lines.

A polyline is an (n, 2) array of points. Its arc length `s` is the cumulative length of its
straight pieces, starting at 0 at the first point.
"""
import math

import numpy as np


def arclength(xy: np.ndarray) -> np.ndarray:
    """Distance along the polyline at each of its points."""
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def length(xy: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def without_repeats(xy: np.ndarray) -> np.ndarray:
    """The polyline without consecutive duplicate points."""
    if len(xy) < 2:
        return xy
    return xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-9]]


def points_at(xy: np.ndarray, s: np.ndarray | float) -> np.ndarray:
    """Points at distances `s` along the polyline (linear between its points)."""
    along = arclength(xy)
    x, y = np.interp(s, along, xy[:, 0]), np.interp(s, along, xy[:, 1])
    return np.stack([x, y], axis=-1)


def resample(xy: np.ndarray, spacing: float) -> np.ndarray:
    """Evenly spaced points along the polyline, both ends kept; the spacing is the one closest
    to `spacing` that divides the length into whole steps."""
    xy = without_repeats(xy)
    total = length(xy)
    return points_at(xy, np.linspace(0.0, total, max(2, int(round(total / spacing)) + 1)))


def cut(xy: np.ndarray, s_from: float, s_to: float) -> np.ndarray:
    """The part of the polyline between two distances along it."""
    if len(xy) < 2:
        return xy
    along = arclength(xy)
    inside = (along > s_from) & (along < s_to)
    return np.vstack([points_at(xy, s_from), xy[inside], points_at(xy, s_to)])


def project(xy: np.ndarray, point: np.ndarray, s_from: float = 0.0,
            s_to: float = math.inf) -> tuple[float, float, float]:
    """(distance, s, heading) of the polyline point nearest `point`, searched between `s_from`
    and `s_to`: the perpendicular foot on the nearest straight piece, or a vertex."""
    a, b = xy[:-1], xy[1:]
    step = b - a
    step_len = np.maximum(np.linalg.norm(step, axis=1), 1e-12)
    start = np.r_[0.0, np.cumsum(step_len)[:-1]]
    # each piece only as far as it lies within the window
    low = np.clip((s_from - start) / step_len, 0.0, 1.0)
    high = np.clip((s_to - start) / step_len, 0.0, 1.0)
    t = np.clip(np.einsum("ij,ij->i", point - a, step) / step_len ** 2, low, high)
    s = start + t * step_len
    gaps = np.linalg.norm(a + t[:, None] * step - point, axis=1)
    gaps[(start + step_len < s_from) | (start > s_to)] = np.inf
    k = int(np.argmin(gaps))
    return float(gaps[k]), float(s[k]), float(math.atan2(step[k, 1], step[k, 0]))


def headings(xy: np.ndarray) -> np.ndarray:
    """Heading at each point, from its neighbors, unwrapped (no jumps of 2 pi)."""
    return np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))


def chord_headings(xy: np.ndarray, half: float) -> np.ndarray:
    """Heading at each point over a chord `half` meters either way: a small sideways step in the
    polyline does not turn it."""
    along = arclength(xy)
    ahead = points_at(xy, np.minimum(along + half, along[-1]))
    behind = points_at(xy, np.maximum(along - half, 0.0))
    d = ahead - behind
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def chord_curvature(xy: np.ndarray, half: float) -> np.ndarray:
    """Signed curvature at each point: that of the circle through the points `half` meters
    before and after it. Robust to the small corners of a polyline."""
    along = arclength(xy)
    at = np.clip(along, half, along[-1] - half)
    a, b, c = points_at(xy, at - half), points_at(xy, at), points_at(xy, at + half)
    u, v = b - a, c - a
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    return 2 * cross / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(c - b, axis=1)
                                  * np.linalg.norm(v, axis=1), 1e-12)
