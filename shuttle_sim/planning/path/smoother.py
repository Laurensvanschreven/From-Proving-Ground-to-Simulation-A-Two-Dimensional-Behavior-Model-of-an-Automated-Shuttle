"""Makes a path drivable: corners filleted, spikes and bends smoothed where tighter than the
shuttle can steer, then a smoothing spline and even waypoints."""
import math
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.interpolate import make_smoothing_spline

from common.geometry import arclength, chord_curvature, chord_headings, points_at, resample

SPACING_M = 0.1
CHORD_HALF_M = 1.0             # curvature and heading measured over a 2 m chord
MIN_TURN_DEG = 15.0
MAX_FILLET_TURN_DEG = 150.0    # a quadratic Bezier cannot turn round: its legs grow without bound
STRAIGHT_M = 3.0               # lane straight for at least this long before and after a corner
STRAIGHT_DEG = 5.0             # ... its heading steady within this
QUIET_FRACTION = 0.1           # a stretch extends until its curvature falls below this share
MERGE_M = 2.0                  # stretches closer than this are one
ATTEMPTS = 3
WINDOW_M = 5.0                 # local smoothing window beyond a spike or bend
OPT_SPACING_M = 0.5
NORMAL_HALF_M = 2.0            # the shifts' direction: the heading over a 4 m chord
# scales of the local smoothing's cost (Bryson: the value that costs 1)
CURVATURE_SCALE = 0.02         # 1/m
CURVATURE_CHANGE_SCALE = 0.01  # 1/m^2
SHIFT_SCALE_M = 0.3
SLACK_WEIGHT = 1e6
FINAL_PAD_M = 5.0              # the path continued at both ends while fitting the spline
FINAL_END_WEIGHT = 1e4


@dataclass(frozen=True)
class Stretch:
    kind: str                  # "corner", "spike" or "bend"
    s_from: float
    s_to: float
    turn_rad: float


@dataclass(frozen=True)
class Drivable:
    xy: np.ndarray             # (n, 2) waypoints, evenly spaced
    yaw: np.ndarray
    curvature: np.ndarray
    left: list[Stretch]        # stretches still tighter than the target


def _wrap(angle: float) -> float:
    return math.remainder(angle, 2 * math.pi)


def bezier_peak_curvature(entry: float, exit_: float, turn_rad: float) -> float:
    """Largest curvature of the quadratic Bezier with these legs around this turn."""
    p0 = np.array([-entry, 0.0])
    p2 = exit_ * np.array([math.cos(turn_rad), math.sin(turn_rad)])
    t = np.linspace(0.0, 1.0, 2001)[:, None]
    first = -2 * (1 - t) * p0 + 2 * t * p2
    second = 2 * (p2 + p0)
    cross = np.abs(first[:, 0] * second[1] - first[:, 1] * second[0])
    return float(np.max(cross / np.linalg.norm(first, axis=1) ** 3))


def fillet_legs(turn_rad: float, target_radius: float,
                entry_fraction: float) -> tuple[float, float]:
    """Entry and exit legs, split by `entry_fraction`, whose Bezier's tightest point has the
    target radius (bisection on their total)."""
    low, high = 1e-3, 500.0
    for _ in range(60):
        total = 0.5 * (low + high)
        peak = bezier_peak_curvature(entry_fraction * total, (1 - entry_fraction) * total,
                                     abs(turn_rad))
        low, high = (total, high) if peak > 1.0 / target_radius else (low, total)
    return entry_fraction * high, (1 - entry_fraction) * high


def _steady(heading: np.ndarray, s: np.ndarray, at: float, forward: bool, length: float) -> bool:
    """Whether the heading stays within STRAIGHT_DEG over `length` from `at`."""
    span = (s >= at) & (s <= at + length) if forward else (s <= at) & (s >= at - length)
    if s[span].size == 0 or np.ptp(s[span]) < 0.9 * length:
        return False
    return float(np.ptp(heading[span])) <= math.radians(STRAIGHT_DEG)


def classify(xy: np.ndarray, target_radius: float, entry_fraction: float) -> list[Stretch]:
    """The stretches of an evenly spaced path tighter than `target_radius`, sorted by kind."""
    s = arclength(xy)
    curvature = np.abs(chord_curvature(xy, CHORD_HALF_M))
    heading = chord_headings(xy, CHORD_HALF_M)
    quiet = QUIET_FRACTION / target_radius
    edges = np.flatnonzero(np.diff(np.r_[0, (curvature > 1.0 / target_radius).astype(int), 0]))
    spans = []
    for i0, i1 in zip(edges[::2], edges[1::2] - 1):          # first and last tight point
        while i0 > 0 and curvature[i0] > quiet:
            i0 -= 1
        while i1 < len(xy) - 1 and curvature[i1] > quiet:
            i1 += 1
        if spans and s[i0] - s[spans[-1][1]] < MERGE_M:
            spans[-1] = (spans[-1][0], i1)
        else:
            spans.append((i0, i1))
    stretches = []
    for i0, i1 in spans:
        turn = _wrap(heading[i1] - heading[i0])
        kind = "spike"
        if abs(turn) >= math.radians(MIN_TURN_DEG):
            kind = "bend"
            if abs(turn) <= math.radians(MAX_FILLET_TURN_DEG):
                # the legs must lie on straight lane, as far as they reach beyond the stretch
                entry, exit_ = fillet_legs(turn, target_radius, entry_fraction)
                half = (s[i1] - s[i0]) / 2
                if (_steady(heading, s, s[i0], False, max(STRAIGHT_M, entry - half))
                        and _steady(heading, s, s[i1], True, max(STRAIGHT_M, exit_ - half))):
                    kind = "corner"
        stretches.append(Stretch(kind, float(s[i0]), float(s[i1]), turn))
    return stretches


def bezier_fillet(xy: np.ndarray, stretch: Stretch, target_radius: float,
                  entry_fraction: float) -> np.ndarray:
    """The path with the corner replaced by its quadratic Bezier fillet."""
    s = arclength(xy)
    heading = chord_headings(xy, CHORD_HALF_M)
    i0 = int(np.searchsorted(s, stretch.s_from))
    i1 = min(int(np.searchsorted(s, stretch.s_to)), len(xy) - 1)
    d_in = np.array([math.cos(heading[i0]), math.sin(heading[i0])])
    d_out = np.array([math.cos(heading[i1]), math.sin(heading[i1])])
    along_in, _ = np.linalg.solve(np.column_stack([d_in, -d_out]), xy[i1] - xy[i0])
    vertex = xy[i0] + along_in * d_in
    entry, exit_ = fillet_legs(stretch.turn_rad, target_radius, entry_fraction)
    # its ends: the path's points nearest to the ends of the legs
    start = float(s[np.argmin(np.linalg.norm(xy - (vertex - entry * d_in), axis=1))])
    end = float(s[np.argmin(np.linalg.norm(xy - (vertex + exit_ * d_out), axis=1))])
    p0, p2 = points_at(xy, start), points_at(xy, end)
    h0, h2 = np.interp(start, s, heading), np.interp(end, s, heading)
    e0, e2 = np.array([math.cos(h0), math.sin(h0)]), np.array([math.cos(h2), math.sin(h2)])
    a0, _ = np.linalg.solve(np.column_stack([e0, -e2]), p2 - p0)
    p1 = p0 + a0 * e0
    t = np.linspace(0.0, 1.0, max(20, int((entry + exit_) / SPACING_M)))[:, None]
    curve = (1 - t) ** 2 * p0 + 2 * t * (1 - t) * p1 + t ** 2 * p2
    return resample(np.vstack([xy[s < start], curve, xy[s > end]]), SPACING_M)


def smooth_locally(xy: np.ndarray, stretch: Stretch, target_radius: float) -> np.ndarray:
    """The path with a window around the stretch smoothed within the curvature limit; outside
    the window, and its first and last two points inside, nothing moves."""
    s = arclength(xy)
    a = int(np.searchsorted(s, max(0.0, stretch.s_from - WINDOW_M)))
    b = int(np.searchsorted(s, min(s[-1], stretch.s_to + WINDOW_M)))
    window = resample(xy[a:b + 1], OPT_SPACING_M)
    if len(window) < 6:
        return xy
    h = chord_headings(window, NORMAL_HALF_M)
    normals = np.column_stack([-np.sin(h), np.cos(h)])
    n = len(window)
    shift = cp.Variable(n)
    slack = cp.Variable(n - 2, nonneg=True)
    p = window + cp.multiply(normals, cp.reshape(shift, (n, 1), order="F"))
    second = p[:-2] - 2 * p[1:-1] + p[2:]              # ≈ curvature · h², along the normal
    third = second[1:] - second[:-1]
    cost = (cp.sum_squares(second) / (OPT_SPACING_M ** 4 * CURVATURE_SCALE ** 2)
            + cp.sum_squares(third) / (OPT_SPACING_M ** 6 * CURVATURE_CHANGE_SCALE ** 2)
            + cp.sum_squares(shift) / SHIFT_SCALE_M ** 2 + SLACK_WEIGHT * cp.sum(slack))
    constraints = [shift[:2] == 0, shift[-2:] == 0,
                   cp.norm(second, 2, axis=1) <= OPT_SPACING_M ** 2 / target_radius + slack]
    cp.Problem(cp.Minimize(cost), constraints).solve(solver=cp.CLARABEL)
    smoothed = window + normals * shift.value[:, None]
    return resample(np.vstack([xy[:a], smoothed, xy[b + 1:]]), SPACING_M)


def fix_tight_spots(xy: np.ndarray, target_radius: float,
                    entry_fraction: float) -> tuple[np.ndarray, list[Stretch]]:
    """Corners first, then spikes and bends, one stretch at a time; returns the path and the
    stretches still too tight."""
    xy = resample(xy, SPACING_M)
    attempts: dict[int, int] = {}
    for _ in range(300):
        stretches = [st for st in classify(xy, target_radius, entry_fraction)
                     if attempts.get(round(st.s_from), 0) < ATTEMPTS]
        if not stretches:
            break
        corners = [st for st in stretches if st.kind == "corner"]
        stretch = corners[0] if corners else stretches[0]
        attempts[round(stretch.s_from)] = attempts.get(round(stretch.s_from), 0) + 1
        if stretch.kind == "corner":
            xy = bezier_fillet(xy, stretch, target_radius, entry_fraction)
        else:
            xy = smooth_locally(xy, stretch, target_radius)
    return xy, classify(xy, target_radius, entry_fraction)


def _continue(xy: np.ndarray) -> np.ndarray:
    """FINAL_PAD_M beyond the path's last point, with the heading and curvature of its last two
    meters (a circle arc; a straight line on a straight end)."""
    s = arclength(xy)
    tail = xy[s >= s[-1] - 2.0]
    curvature = 0.0
    if len(tail) >= 5:
        curvature = float(chord_curvature(tail, min(1.0, (len(tail) - 1) * SPACING_M / 2))[-1])
    chord = xy[-1] - xy[-1 - min(10, len(xy) - 1)]
    # a chord's direction is the heading halfway along it: turn it on to the end
    heading = math.atan2(chord[1], chord[0]) + curvature * np.linalg.norm(chord) / 2
    steps = np.arange(1, int(round(FINAL_PAD_M / SPACING_M)) + 1) * SPACING_M
    if abs(curvature) < 1e-9:
        return xy[-1] + steps[:, None] * np.array([math.cos(heading), math.sin(heading)])
    angle = heading + curvature * steps
    return xy[-1] + np.column_stack([np.sin(angle) - math.sin(heading),
                                     math.cos(heading) - np.cos(angle)]) / curvature


def final_smooth(xy: np.ndarray, spacing: float,
                 max_shift: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The smoothing spline through the path moving no point more than `max_shift`, sampled
    every `spacing` along its true arc length: waypoints, heading and curvature."""
    padded = np.vstack([_continue(xy[::-1])[::-1], xy, _continue(xy)])
    s_all = arclength(padded)
    first = (len(padded) - len(xy)) // 2
    last = first + len(xy) - 1
    weights = np.ones(len(s_all))
    weights[[first, last]] = FINAL_END_WEIGHT
    s = s_all[first:last + 1]

    def fitted(lam):
        return (make_smoothing_spline(s_all, padded[:, 0], w=weights, lam=lam),
                make_smoothing_spline(s_all, padded[:, 1], w=weights, lam=lam))

    def shift(fx, fy):
        return float(np.max(np.hypot(fx(s) - xy[:, 0], fy(s) - xy[:, 1])))

    low, high = 1e-6, 1e3
    # bisection on log(lam)
    for _ in range(15):
        lam = math.sqrt(low * high)
        low, high = (lam, high) if shift(*fitted(lam)) <= max_shift else (low, lam)
    fx, fy = fitted(low)
    # true arc length of the spline, measured densely, then even steps along it
    dense = np.linspace(s[0], s[-1], 10 * len(s))
    along = arclength(np.column_stack([fx(dense), fy(dense)]))
    at = np.interp(np.linspace(0.0, along[-1], max(2, int(round(along[-1] / spacing)) + 1)),
                   along, dense)
    dx, dy, ddx, ddy = fx(at, 1), fy(at, 1), fx(at, 2), fy(at, 2)
    yaw = np.unwrap(np.arctan2(dy, dx))
    curvature = (dx * ddy - dy * ddx) / (dx ** 2 + dy ** 2) ** 1.5
    return np.column_stack([fx(at), fy(at)]), yaw, curvature


def make_drivable(xy: np.ndarray, target_radius: float, entry_fraction: float,
                  final_shift_m: float, spacing: float) -> Drivable:
    fixed, left = fix_tight_spots(xy, target_radius, entry_fraction)
    waypoints, yaw, curvature = final_smooth(fixed, spacing, final_shift_m)
    return Drivable(waypoints, yaw, curvature, left)
