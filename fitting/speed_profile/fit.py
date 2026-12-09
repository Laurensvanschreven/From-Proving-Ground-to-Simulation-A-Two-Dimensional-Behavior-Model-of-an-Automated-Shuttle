"""Fit the speed profile on free stretches of the calibration runs: levels (cruise, turn speed),
ramp rates and jerks of every free event, then the turn onset and release by grid search."""
import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit, minimize

from common.geometry import arclength, project
from common.params import load_params
from common.scenario import Pose, Scenario, Track
from preprocessing.recordings.sync import launch_shape
from shuttle_sim.config import SimConfig
from shuttle_sim.planning.speed_profile import build, plateau_span, turn_extents
from shuttle_sim.planning.path.path_builder import build_path
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.planning.route.search import plan_route
from shuttle_sim.planning.route.snap import snap
from shuttle_sim.world.map import load_map
from shuttle_sim.world.scenario import load_scenario, split_of

ANCHOR_XY = (763.06, 1700.0)      # on the southbound approach of junction 1099
# free acceleration ramps (the launch analysis)
RAMP_MIN_ACCEL = 0.15
RAMP_MIN_S = 2.0
RAMP_TRIM_START_S = 1.0
RAMP_TRIM_END_S = 0.5
RAMP_MIN_SAMPLES = 10
ENGAGED_GAP_M = 20.0
ENGAGED_BEARING_DEG = 45.0
# launch and cruise
PEAK_HOLD_S = 3.0               # a first speed peak no faster speed follows within this
CONSTANT_ACCEL = 0.05           # m/s², a held speed ...
CONSTANT_S = 3.0                # ... for at least this long ...
CONSTANT_SPREAD_KMH = 0.5       # ... varying less than this
CRUISE_ABOVE_KMH = 15.0         # held speeds above this, no vehicle engaged, are the cruise
DIP_KMH = 0.3                   # a launch that dips more than this, or pauses longer than
PAUSE_S = 0.5                   # this, is not steady (its shape is not the shuttle's own)
# categories whose first speed peak is free cruise
CLEAN_LAUNCH_CATEGORIES = frozenset({"cut_in", "cut_in_30_kph", "parallel", "parallel_right",
                                     "vehicle_with_pallet", "vehicle_with_2_pallet"})
# turns
CURVATURE_GRID_M = 1.0
SMOOTH_SAMPLES = 7
TURN_SEARCH_M = (0.0, 70.0)       # from the anchor
EXTENT_KAPPA = 0.03               # the turn window for the cornering speed
# cornering speed
POSITION_BINS = 40
FLAG_MADS = 2.0
MIN_BIN_SAMPLES = 3
# interactions
HARD_BRAKE = 1.0                  # m/s²
# events
EVENT_ACCEL = 0.15            # m/s², an event: |acceleration| above this ...
EVENT_MIN_S = 2.0             # ... for at least this long
AROUND_S = 1.5                # fitted with this much before and after (not past the next event)
SIDE_S = 1.0                  # the driving before / after an event: its mean over this long
SIDE_ACCEL = 0.15             # m/s², accelerating or braking on a side above this
STANDSTILL_MPS = 0.1
STOP_END_MPS = 0.3            # a braking ending below this is a stop
PLATEAU_KMH = (6.5, 10.0)     # a braking ending in this band is into a turn
JERK_BOUND = 30.0             # fit_ramp's upper bound on a jerk: an edge there is a step
# offsets
LEADS = np.arange(-0.30, 0.30 + 1e-9, 0.0025)   # shares of the turn's length A-B
EXIT_FROM_B_M = 10.0          # the exit: from this far before B on
MIN_EXIT_SAMPLES = 20
# the values the junction runs see, for the check (the cruise is hardly reached on them)
CHECKED = ("plateau_kmh", "launch_mps2", "brake_mps2", "launch_onset", "start_lead", "end_lead")


@dataclass
class Drive:
    name: str
    ego: Track
    s: np.ndarray                 # arc length from the launch
    other: Track | None
    reacting: np.ndarray | None = None   # per sample: braking for, or recovering from, a yield

    def __post_init__(self):
        if self.reacting is None:
            self.reacting = reacting(self.ego)


def reacting(ego: Track) -> np.ndarray:
    """Per sample: part of a hard braking (> HARD_BRAKE) and the recovery after it, from where
    the speed last stopped falling before it to where it is back at that level."""
    v = ego.speed
    falling = np.gradient(v, ego.t) < 0
    hard = np.flatnonzero(-np.gradient(v, ego.t) > HARD_BRAKE)
    mask = np.zeros(len(v), bool)
    for k in hard:
        if mask[k]:
            continue
        start = k
        while start > 0 and falling[start - 1]:
            start -= 1
        back = np.flatnonzero(v[k:] >= v[start])
        mask[start:k + (back[0] if len(back) else len(v) - k)] = True
    return mask


def drive(scenario: Scenario) -> Drive:
    ego = scenario.recorded_ego
    other = scenario.agents[0].track if scenario.agents else None
    return Drive(scenario.name, ego, arclength(np.column_stack([ego.x, ego.y])), other)


# ---- free acceleration ramps -------------------------------------------------------------------

def engaged(d: Drive) -> np.ndarray:
    """Per sample: another vehicle close ahead, so the speed is paced by it."""
    ego, other = d.ego, d.other
    if other is None:
        return np.zeros(len(ego.t), bool)
    overlap = (ego.t >= other.t[0]) & (ego.t <= other.t[-1])
    dx = np.interp(ego.t, other.t, other.x) - ego.x
    dy = np.interp(ego.t, other.t, other.y) - ego.y
    bearing = np.angle(np.exp(1j * (np.arctan2(dy, dx) - ego.yaw)))
    return (overlap & (np.hypot(dx, dy) < ENGAGED_GAP_M)
            & (np.abs(bearing) < math.radians(ENGAGED_BEARING_DEG)))


def acceleration_ramps(d: Drive) -> list[dict]:
    """Every sustained acceleration ramp: its samples, fitted slope and whether it is free."""
    if d.ego.accel is None:
        return []
    logged = np.isfinite(d.ego.accel) & ~d.reacting   # without a logged acceleration: left out
    ego, busy = d.ego.subset(logged), engaged(d)[logged]
    t, v, above = ego.t, ego.speed, ego.accel > RAMP_MIN_ACCEL
    ramps, i = [], 0
    while i < len(t):
        if not above[i]:
            i += 1
            continue
        j = i
        while j < len(t) and above[j]:
            j += 1
        if t[j - 1] - t[i] >= RAMP_MIN_S:
            lo = i + np.searchsorted(t[i:j] - t[i], RAMP_TRIM_START_S)
            hi = i + np.searchsorted(t[i:j] - t[i], t[j - 1] - t[i] - RAMP_TRIM_END_S)
            if hi - lo < RAMP_MIN_SAMPLES:
                lo, hi = i, j
            slope, intercept = np.polyfit(t[lo:hi], v[lo:hi], 1)
            ramps.append(dict(name=d.name, t=t[i:j], v=v[i:j], t_fit=t[lo:hi], v_fit=v[lo:hi],
                              slope=float(slope), intercept=float(intercept),
                              free=bool(busy[i:j].mean() < 0.5)))
        i = j
    return ramps


def ramp(t, v0, a, jerk_start, jerk_end, t0, t_end):
    """One acceleration ramp from v0 at t0: the acceleration rises at `jerk_start` to `a`, holds,
    and falls at `jerk_end` to zero, which it reaches at `t_end`."""
    t_up, t_down = a / jerk_start, a / jerk_end
    tt = np.clip(t - t0, 0.0, None)
    hold = max(t_end - t0 - t_up - t_down, 0.0)
    v = np.where(tt < t_up, v0 + 0.5 * jerk_start * tt ** 2, v0 + 0.5 * a * t_up + a * (tt - t_up))
    v_held = v0 + 0.5 * a * t_up + a * hold
    d = tt - t_up - hold
    v = np.where(d > 0, v_held + a * d - 0.5 * jerk_end * d ** 2, v)
    return np.where(d > t_down, v_held + 0.5 * a * t_down, v)


def fit_ramp(t: np.ndarray, v: np.ndarray) -> np.ndarray | None:
    """(v0, a, jerk_start, jerk_end, t0, t_end) of one ramp, or None when the fit fails."""
    try:
        return curve_fit(ramp, t, v, p0=[v[0], 0.47, 0.5, 0.5, t[0] + 0.5, t[-1] - 0.5],
                         bounds=([v.min() - 1, 0.2, 0.02, 0.02, t[0] - 1, t[0]],
                                 [v.max(), 1.0, 30.0, 30.0, t[-1], t[-1] + 1]),
                         maxfev=20000)[0]
    except (RuntimeError, ValueError):
        return None


# ---- the launch and the cruise --------------------------------------------------------------

LAUNCH_ONSET_S = 3.0          # a launch's start and onset jerk from its first seconds ...
LAUNCH_END_SHARE = 0.9        # ... its rate up to this share of its first held peak
LOGGED_FROM_S = 0.2           # ... where the acceleration is logged from at least this early


def launches_from_rest(drives: list[Drive]) -> list[dict]:
    """Free launches from rest: onset jerk from the first seconds, then the rate over the
    whole launch, fitted with launch_shape."""
    from scipy.optimize import least_squares
    out = []
    for d in drives:
        e = d.ego
        if e.accel is None:
            continue
        peak = first_speed_peak(e.t, e.speed)
        reached = np.flatnonzero(e.speed[:peak + 1] >= LAUNCH_END_SHARE * e.speed[peak])
        t_end = max(float(e.t[reached[0]]) if len(reached) else float(e.t[peak]), LAUNCH_ONSET_S)
        keep = (e.t <= t_end) & np.isfinite(e.accel)
        early = e.t < LOGGED_FROM_S
        if keep.sum() < 30 or not np.isfinite(e.accel[early]).any():
            continue
        if (engaged(d) | d.reacting)[e.t <= t_end].any():
            continue
        t, v, a = e.t[keep], e.speed[keep], e.accel[keep]

        def residual(p, part):
            speed, accel = launch_shape(t[part], *p)
            return np.r_[(speed - v[part]) / 0.05, (accel - a[part]) / 0.1]

        onset = t <= LAUNCH_ONSET_S
        first = least_squares(lambda p: residual(p, onset), x0=[0.0, 0.8, 0.48],
                              bounds=([-0.5, 0.05, 0.3], [1.0, 20.0, 0.7]))
        start, jerk = first.x[0], first.x[1]
        whole = np.ones(len(t), bool)
        rate = least_squares(lambda p: residual((start, jerk, p[0]), whole), x0=[first.x[2]],
                             bounds=([0.3], [0.7])).x[0]
        out.append(dict(name=d.name, start=float(start), jerk=float(jerk), rate=float(rate),
                        end_s=t_end))
    return out

def first_speed_peak(t: np.ndarray, v: np.ndarray) -> int:
    """First sample that no speed in the next PEAK_HOLD_S exceeds: the end of the launch."""
    for i in range(1, len(v)):
        ahead = (t > t[i]) & (t <= t[i] + PEAK_HOLD_S)
        if t[-1] - t[i] < PEAK_HOLD_S:
            break
        if v[i] >= v[i - 1] and np.all(v[ahead] <= v[i]):
            return i
    return len(v) - 1


def steady(t: np.ndarray, v: np.ndarray, accel: np.ndarray | None) -> bool:
    """A launch without a dip (more than DIP_KMH) or a pause (acceleration below
    RAMP_MIN_ACCEL for over PAUSE_S before 90 % of the peak)."""
    if (np.maximum.accumulate(v) - v).max() * 3.6 > DIP_KMH:
        return False
    if accel is None:
        return True
    low = (np.nan_to_num(accel, nan=1.0) < RAMP_MIN_ACCEL) & (v < 0.9 * v[-1])
    paused = 0.0
    for i in range(1, len(t)):
        paused = paused + t[i] - t[i - 1] if low[i] else 0.0
        if paused > PAUSE_S:
            return False
    return True


def constant_speeds(drives: list[Drive]) -> list[dict]:
    """Every stretch where the speed is held: acceleration below CONSTANT_ACCEL for at least
    CONSTANT_S, the speed varying less than CONSTANT_SPREAD_KMH, no yielding."""
    out = []
    for d in drives:
        t, v = d.ego.t, d.ego.speed
        held = (np.abs(np.gradient(v, t)) < CONSTANT_ACCEL) & (v > 0.5) & ~d.reacting
        busy = engaged(d)
        i = 0
        while i < len(t):
            if not held[i]:
                i += 1
                continue
            j = i
            while j < len(t) and held[j]:
                j += 1
            if t[j - 1] - t[i] >= CONSTANT_S and np.ptp(v[i:j]) * 3.6 < CONSTANT_SPREAD_KMH:
                out.append(dict(name=d.name, t=t[i:j] - t[i], v_kmh=v[i:j] * 3.6,
                                kmh=float(np.median(v[i:j]) * 3.6),
                                engaged=bool(busy[i:j].mean() > 0.5)))
            i = j
    return out


def launches(drives: list[Drive]) -> list[dict]:
    """Each run's launch, from rest to its first sustained speed peak."""
    out = []
    for d in drives:
        k = first_speed_peak(d.ego.t, d.ego.speed)
        v, t = d.ego.speed[:k + 1], d.ego.t[:k + 1]
        out.append(dict(name=d.name, t=t, v=v, peak_kmh=float(v[-1] * 3.6),
                        peak_t=float(t[-1]), peak_s=float(d.s[k]),
                        clean=d.name.split("/")[0] in CLEAN_LAUNCH_CATEGORIES,
                        steady=steady(t, v, d.ego.accel[:k + 1])))
    return out


# ---- turns ------------------------------------------------------------------------------------

def curvature(d: Drive) -> np.ndarray:
    """|dψ/ds| per sample, differenced over a fixed distance (not over time, which blows up at
    low speed)."""
    grid = np.arange(d.s[0], d.s[-1], CURVATURE_GRID_M)
    if len(grid) < 3:
        return np.zeros(len(d.s))
    kappa = np.gradient(np.interp(grid, d.s, np.unwrap(d.ego.yaw)), grid)
    return np.abs(np.interp(d.s, grid, kappa))


def box_smooth(a: np.ndarray, n: int = SMOOTH_SAMPLES) -> np.ndarray:
    if a.size < n:
        return a
    return np.convolve(np.pad(a, n // 2, mode="edge"), np.ones(n) / n, mode="valid")


def anchor_index(d: Drive) -> int:
    return int(np.argmin(np.hypot(d.ego.x - ANCHOR_XY[0], d.ego.y - ANCHOR_XY[1])))


def _search(d: Drive) -> tuple[np.ndarray, np.ndarray]:
    rel = d.s - d.s[anchor_index(d)]
    idx = np.flatnonzero((rel >= TURN_SEARCH_M[0]) & (rel <= TURN_SEARCH_M[1]))
    return idx, box_smooth(curvature(d)[idx])


def turns(d: Drive) -> list[tuple[int, int | None]]:
    """(start A, end B) indices of every turn near the junction; B is None when the drive ends
    before the turn does."""
    idx, kappa = _search(d)
    return [(int(idx[a]), None if b is None else int(idx[b]))
            for a, b in turn_extents(d.s[idx], kappa, load_params("speed_profile"))]


def turn_window(d: Drive) -> tuple[float, float]:
    """(start, end) from the anchor: up the curvature rise from EXTENT_KAPPA to where it began,
    the end where it falls back to that same height."""
    idx, kappa = _search(d)
    above = np.flatnonzero(kappa > EXTENT_KAPPA)
    j = int(above[0])
    while j > 0 and kappa[j - 1] < kappa[j]:
        j -= 1
    start, level = j, kappa[j]
    j = int(above[-1])
    while j < len(kappa) - 1 and kappa[j] > level:
        j += 1
    ref = d.s[anchor_index(d)]
    return float(d.s[idx[start]] - ref), float(d.s[idx[j]] - ref)


def drives_the_turn(d: Drive) -> bool:
    """The drive passes the anchor and turns into the junction: its heading changes by at least
    15° in the next 70 m (the runs stopping at the yield line turn by about 2°)."""
    k = anchor_index(d)
    if math.hypot(d.ego.x[k] - ANCHOR_XY[0], d.ego.y[k] - ANCHOR_XY[1]) > 2.0:
        return False
    ahead = d.s <= d.s[k] + TURN_SEARCH_M[1]
    yaw = np.unwrap(d.ego.yaw)
    return bool(np.abs(yaw[ahead][k:] - yaw[k]).max() > math.radians(15))


# ---- cornering speed --------------------------------------------------------------------------

def cornering_speed(corner: list[Drive]) -> dict:
    windows = [turn_window(d) for d in corner]
    start, end = (float(np.median([w[i] for w in windows])) for i in (0, 1))
    v, frac, names = [], [], []
    for d in corner:
        rel = d.s - d.s[anchor_index(d)]
        window = (rel >= start) & (rel <= end)
        s = rel[window]
        keep = ~d.reacting[window]
        v.append(d.ego.speed[window][keep] * 3.6)
        frac.append(((s - s[0]) / max(s[-1] - s[0], 1e-9))[keep])
        names += [d.name] * keep.sum()
    v, frac = np.concatenate(v), np.concatenate(frac)
    bins = np.clip((frac * POSITION_BINS).astype(int), 0, POSITION_BINS - 1)
    flagged = np.zeros(len(v), bool)
    for b in range(POSITION_BINS):
        sel = bins == b
        if sel.sum() >= MIN_BIN_SAMPLES:
            median = np.median(v[sel])
            mad = 1.4826 * np.median(np.abs(v[sel] - median))
            if mad > 0:
                flagged[sel] = median - v[sel] > FLAG_MADS * mad
    return dict(v_kmh=float(np.median(v[~flagged])), window=(start, end), samples_kmh=v,
                fraction=frac, flagged=flagged)


# ---- step 2: events ------------------------------------------------------------------------

def _side(t, v, accel, at: float, before: bool) -> str:
    window = (t >= at - SIDE_S) & (t < at) if before else (t > at) & (t <= at + SIDE_S)
    if not window.any():
        return "unknown"
    if v[window].mean() < STANDSTILL_MPS:
        return "standstill"
    a = accel[window].mean()
    return "accelerating" if a > SIDE_ACCEL else "braking" if a < -SIDE_ACCEL else "constant"


def events(drives: list[Drive]) -> list[dict]:
    """Every free acceleration and braking stretch, fitted with the ramp model and labeled."""
    out = []
    for d in drives:
        e = d.ego
        if e.accel is None:
            continue
        t, v = e.t, e.speed
        accel = np.nan_to_num(e.accel, nan=0.0)
        busy = engaged(d) | d.reacting
        sign = np.where(accel > EVENT_ACCEL, 1, np.where(accel < -EVENT_ACCEL, -1, 0))
        stretches, i = [], 0
        while i < len(t):
            if sign[i] == 0:
                i += 1
                continue
            j = i
            while j < len(t) and sign[j] == sign[i]:
                j += 1
            if t[j - 1] - t[i] >= EVENT_MIN_S:
                stretches.append((i, j, int(sign[i])))
            i = j
        for k, (i, j, s) in enumerate(stretches):
            lo = t[i] - AROUND_S if k == 0 else max(t[i] - AROUND_S, t[stretches[k - 1][1] - 1])
            hi = (t[j - 1] + AROUND_S if k == len(stretches) - 1
                  else min(t[j - 1] + AROUND_S, t[stretches[k + 1][0]]))
            around = (t >= lo) & (t <= hi)
            if busy[around].any():
                continue
            p = fit_ramp(t[around], s * v[around])
            if p is None:
                continue
            _, rate, j_on, j_off, t0, t1 = p
            end_kmh = 3.6 * float(np.interp(t1, t, v))
            if s < 0:
                to = ("stop" if end_kmh / 3.6 < STOP_END_MPS
                      else "turn" if PLATEAU_KMH[0] <= end_kmh <= PLATEAU_KMH[1] else "other")
            else:
                to = "cruise" if end_kmh > CRUISE_ABOVE_KMH else "other"
            out.append(dict(name=d.name, kind="accelerating" if s > 0 else "braking",
                            rate=float(rate), on=float(j_on), off=float(j_off),
                            before=_side(t, v, accel, t0, True),
                            after=_side(t, v, accel, t1, False), to=to,
                            t=t[around], v=v[around], p=p))
    return out


def event_groups(found: list[dict]) -> dict[str, list[tuple[float, dict]]]:
    """The samples (value, event) of every rate and jerk of the profile."""
    acc = [e for e in found if e["kind"] == "accelerating"]
    brk = [e for e in found if e["kind"] == "braking"]
    return dict(
        brake_mps2=[(e["rate"], e) for e in brk if e["to"] == "turn"],
        stop_decel_mps2=[(e["rate"], e) for e in brk if e["to"] == "stop"],
        braking_ends=[(e["off"], e) for e in brk if e["to"] != "stop"
                      and e["after"] in ("constant", "accelerating")],
        falls=[(e["off"], e) for e in acc] + [(e["on"], e) for e in brk if e["to"] != "stop"
                                              and e["before"] in ("constant", "accelerating")],
        stop_onset=[(e["on"], e) for e in brk if e["to"] == "stop"],
        stop_end=[(e["off"], e) for e in brk if e["to"] == "stop"])


# ---- step 3: offsets -------------------------------------------------------------------------

def profile_params(theta: dict) -> dict:
    """params/speed_profile with the fitted values in `theta`."""
    return load_params("speed_profile") | {k: v for k, v in theta.items() if k in (
        "cruise_kmh", "plateau_kmh", "launch_mps2", "brake_mps2", "stop_decel_mps2",
        "start_lead", "end_lead")} | dict(jerk_mps3=theta["launch_onset"])


def planned_path(scenario: Scenario, cfg: SimConfig, graph):
    """The path the simulation plans from the run's start to its goal."""
    route = plan_route(graph, snap(graph, scenario.start, cfg.route)[0],
                       snap(graph, scenario.goal, cfg.route))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_path(graph, route, scenario.start, scenario.goal, cfg.path, cfg.smoothing,
                          load_params("vehicle"), load_params("path"))


DRIVEN_SMOOTH_M = 2.0          # driven_path: the recorded line smoothed over this,
JOINT_SMOOTH_M = 8.0           # ... and its joint with the planned rest over this


def _smooth_keeping_ends(values: np.ndarray, n: int) -> np.ndarray:
    """Moving average over n samples, ends kept by point reflection."""
    h = n // 2
    if h == 0 or len(values) <= h + 1:
        return values
    padded = np.r_[2 * values[0] - values[h:0:-1], values, 2 * values[-1] - values[-2:-h - 2:-1]]
    return np.convolve(padded, np.ones(2 * h + 1) / (2 * h + 1), "valid")


def driven_path(scenario: Scenario, cfg: SimConfig, graph, spacing_m: float = 0.1):
    """The recorded line (smoothed), continued to the goal as planned."""
    from shuttle_sim.messages import Path
    ego = scenario.recorded_ego
    half = load_params("vehicle")["no_slip_behind_gps_m"]
    xy = np.column_stack([ego.x - half * np.cos(ego.yaw), ego.y - half * np.sin(ego.yaw)])
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    moving = np.r_[True, np.diff(d) > 1e-3]
    xy, d = xy[moving], d[moving]
    s = np.arange(0.0, d[-1], spacing_m)
    x, y = np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])
    n = max(1, int(round(DRIVEN_SMOOTH_M / spacing_m)))
    kernel = np.ones(n) / n
    x, y = _smooth_keeping_ends(x, n), _smooth_keeping_ends(y, n)
    end = Pose(float(x[-1]), float(y[-1]), float(math.atan2(y[-1] - y[-2], x[-1] - x[-2])))
    goal = scenario.goal
    if math.hypot(goal.x - end.x, goal.y - end.y) > 2.0:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                route = plan_route(graph, snap(graph, end, cfg.route)[0], snap(graph, goal, cfg.route))
                rest = build_path(graph, route, end, goal, cfg.path, cfg.smoothing,
                                  load_params("vehicle"), load_params("path"))
            joint = len(x)
            x, y = np.r_[x, rest.x[1:]], np.r_[y, rest.y[1:]]
            # joint with the planned line smoothed, so it is no turn
            m = int(round(JOINT_SMOOTH_M / spacing_m))
            lo, hi = max(joint - 2 * m, 0), min(joint + 2 * m, len(x))
            k2 = np.ones(m) / m
            for arr in (x, y):
                part = arr[max(lo - m, 0):min(hi + m, len(arr))]
                cnt = np.convolve(np.ones(len(part)), k2, "same")
                sm = np.convolve(part, k2, "same") / cnt
                arr[lo:hi] = sm[lo - max(lo - m, 0):hi - max(lo - m, 0)]
        except Exception:
            pass
    pts = np.column_stack([x, y])
    s = arclength(pts)
    yaw = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    kappa = np.convolve(np.gradient(yaw, s), kernel, "same") / np.convolve(np.ones(len(s)), kernel,
                                                                           "same")
    return Path(x=x, y=y, yaw=yaw, s=s, curvature=kappa)


def along_path(path, ego: Track) -> np.ndarray:
    """The recorded reference point's distance along `path`."""
    half = load_params("vehicle")["no_slip_behind_gps_m"]
    xy = np.column_stack([path.x, path.y])
    rear = np.column_stack([ego.x - half * np.cos(ego.yaw), ego.y - half * np.sin(ego.yaw)])
    return np.array([project(xy, p)[1] for p in rear])


class Junction:
    """The junction runs on the paths the simulation plans for them: the turn A-B is found on
    that path as the simulation finds it, the recorded speed placed along it."""

    def __init__(self, corner: list[Drive]) -> None:
        cfg, graph = SimConfig(), build_lane_graph(load_map())
        params = load_params("speed_profile")
        self.runs = []
        for d in corner:
            path = planned_path(load_scenario(d.name, split_of(d.name)), cfg, graph)
            at = along_path(path, d.ego)
            a_rec, b_rec = turns(d)[0]
            final = np.zeros(len(d.s), bool)       # the run's own final stop, not scored
            if b_rec is not None and d.ego.speed[-1] < 0.3:
                final[b_rec + int(np.argmax(d.ego.speed[b_rec:])):] = True
            a, b = min(turn_extents(path.s, np.abs(path.curvature), params),
                       key=lambda ab: abs(path.s[ab[0]] - at[a_rec]))
            scored = ~d.reacting & ~final & (at > 0.0) & (at < path.s[-1])
            b_m = path.s[-1] if b is None else path.s[b]
            exit_ = scored & (at >= b_m - EXIT_FROM_B_M)
            self.runs.append(dict(d=d, path=path, at=at, a=path.s[a],
                                  b=None if b is None else path.s[b], scored=scored,
                                  approach=scored & (at < b_m - EXIT_FROM_B_M),
                                  exit=exit_ if exit_.sum() >= MIN_EXIT_SAMPLES else None))

    def profile(self, run: dict, theta: dict) -> np.ndarray:
        """The simulation's profile along the run's planned path (m/s), launched from the
        recorded first speed, without the stop at the path end."""
        plateau = plateau_span(run["a"], run["b"], float(run["path"].s[-1]), theta)
        return build(run["path"].s, [plateau], profile_params(theta),
                     float(run["d"].ego.speed[0]), stop=False).v

    def rms(self, theta: dict, part: str = "scored") -> np.ndarray:
        """Per run RMS [km/h] over its `part` (scored / approach / exit; the runs without an
        exit left out of the exit)."""
        out = []
        for run in self.runs:
            if run[part] is None:
                continue
            v = np.interp(run["at"], run["path"].s, self.profile(run, theta))
            gap = 3.6 * (v - run["d"].ego.speed)
            out.append(np.sqrt(np.mean(gap[run[part]] ** 2)))
        return np.array(out)

    def loss(self, theta: dict, part: str = "scored") -> float:
        return float(np.median(self.rms(theta, part)))


def offsets(junction: Junction, theta: dict) -> tuple[dict, dict]:
    """Each offset over LEADS (shares of the turn's length) on the part of the runs it shapes.
    The two parts lie a plateau apart, so they are searched one after the other."""
    curves = {}
    theta = dict(theta, start_lead=0.0, end_lead=0.0)
    for key, part in (("start_lead", "approach"), ("end_lead", "exit")):
        per_run = np.array([junction.rms(theta | {key: x}, part) for x in LEADS])
        theta[key] = round(float(LEADS[np.argmin(np.median(per_run, axis=1))]), 4)
        curves[key] = per_run
    return theta, curves


# ---- step 4: check ---------------------------------------------------------------------------

def check(junction: Junction, theta: dict) -> dict:
    """Nelder-Mead over the values the junction runs see, from the fitted ones."""
    x0 = np.array([theta[k] for k in CHECKED])

    def loss(x):
        values = dict(zip(CHECKED, x))
        if any(values[k] <= 0 for k in CHECKED[:4]):
            return 1e3
        return junction.loss(theta | values)

    result = minimize(loss, x0, method="Nelder-Mead",
                      options=dict(maxiter=600, xatol=1e-3, fatol=1e-4))
    return dict(before=loss(x0), after=float(result.fun),
                moved={k: (float(a), float(b)) for k, a, b in zip(CHECKED, x0, result.x)})


# ---- all steps -------------------------------------------------------------------------------

def fit(drives: list[Drive], with_check: bool = False) -> dict:
    corner = [d for d in drives if drives_the_turn(d)]
    held = constant_speeds(drives)
    plateau = cornering_speed(corner)
    theta = dict(cruise_kmh=float(np.median([h["kmh"] for h in held if h["kmh"] >
                                             CRUISE_ABOVE_KMH and not h["engaged"]])),
                 plateau_kmh=plateau["v_kmh"])
    found = events(drives)
    groups = event_groups(found)
    rest = launches_from_rest(drives)
    groups |= dict(launch_mps2=[(x["rate"], x) for x in rest],
                   launch_onset=[(x["jerk"], x) for x in rest])
    theta |= {k: float(np.median([value for value, _ in xs])) for k, xs in groups.items()}
    junction = Junction(corner)
    theta, curves = offsets(junction, theta)
    return dict(theta=theta, held=held, corner=corner, plateau=plateau, events=found,
                groups=groups, junction=junction, curves=curves,
                check=check(junction, theta) if with_check else None,
                ramps=[r for d in drives for r in acceleration_ramps(d)],
                launches=launches(drives))
