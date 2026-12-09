"""Speed profile along the path with nobody around:
1. turns from the path's curvature,
2. targets: cruise, and a plateau in every turn,
3. ramps: braking into and rising out of each plateau, launch and stop,
4. base: the lowest of targets and ramps (straight pieces in v^2(s)),
5. corners where two pieces meet,
6. each corner rounded at the jerk of its transition."""
from dataclasses import dataclass

import numpy as np

from shuttle_sim.config import SpeedProfileConfig
from shuttle_sim.messages import Path

STILL_MPS2 = 1e-3       # a piece accelerating or braking less than this is constant
STANDSTILL_MPS = 0.05   # a piece this slow is standstill
MIN_SPEED_MPS = 0.3     # an interval's time Δs / v takes at least this speed
FALL_STEP_MPS2 = 0.05   # a fall in acceleration between two grid intervals: a step to round
LINE_OFFSET = 3         # grid intervals between a step and the lines read on either side of it

# the transitions rounded with the one jerk (params `jerk_mps3`); the others are left a step
ROUNDED = {"braking_constant", "braking_accelerating", "accelerating_constant",
           "accelerating_braking", "constant_braking", "constant_accelerating",
           "braking_standstill"}


def _flat_edge(kappa: np.ndarray, s: np.ndarray, i: int, step: int, flat_kappa: float,
               flat_sustain_m: float) -> int:
    """From i outward to where the road stays flat for `flat_sustain_m`."""
    start = i
    while 0 <= i < len(kappa):
        if kappa[i] <= flat_kappa:
            j = i
            while 0 <= j < len(kappa) and kappa[j] <= flat_kappa:
                if abs(s[j] - s[i]) >= flat_sustain_m:
                    return i
                j += step
        i += step
    return start


def heading_turned(s: np.ndarray, kappa: np.ndarray, i: int, window_m: float) -> float:
    """How far the heading turns within `window_m` either side of index i [deg]: the integral of
    |curvature| `kappa`."""
    near = np.abs(s - s[i]) <= window_m
    return float(np.degrees(np.trapezoid(kappa[near], s[near]))) if near.sum() > 1 else 0.0


def turn_extents(s: np.ndarray, kappa: np.ndarray, params: dict) -> list[tuple[int, int | None]]:
    """Step 1: (start A, end B) indices of every turn along `s`, from |curvature| `kappa`; B is
    None when the line ends before the turn does."""
    above = kappa > params["turn_kappa"]
    flat = (params["flat_kappa"], params["flat_sustain_m"])
    found, i = [], 0
    while i < len(above):
        if not above[i]:
            i += 1
            continue
        j = i
        while j < len(above) and above[j]:
            j += 1
        peak = i + int(np.argmax(kappa[i:j]))
        if (s[min(j, len(s) - 1)] - s[i] >= params["turn_sustain_m"]
                and heading_turned(s, kappa, peak, params["turn_heading_window_m"])
                >= params["turn_heading_deg"]):
            a = _flat_edge(kappa, s, i, -1, *flat)
            b = _flat_edge(kappa, s, j - 1, +1, *flat) if j < len(above) else None
            if found and (found[-1][1] is None or a <= found[-1][1]):
                # walked out to the same flat road as the turn before: one turn
                prev_b = found[-1][1]
                found[-1] = (found[-1][0], None if None in (prev_b, b) else max(prev_b, b))
            else:
                found.append((a, b))
        i = j
    return found


def plateau_kmh(params: dict, peak_kappa: float | None = None) -> float:
    """A turn's plateau: `plateau_kmh` at the junction 1099 turn's curvature, moved along the
    turn line with the turn's peak curvature (None: plateau_kmh)."""
    if peak_kappa is None:
        return params["plateau_kmh"]
    line = params["turn_line"]
    return params["plateau_kmh"] + line["slope_kmh"] * (peak_kappa - line["kappa"])


def plateau_span(s_a: float, s_b: float | None, s_end: float,
                 params: dict) -> tuple[float, float | None]:
    """Where a turn's plateau starts and ends along the path, from its start A and end B (None:
    past the path's end `s_end`, the plateau then open)."""
    length = (s_end if s_b is None else s_b) - s_a
    return (s_a + params["start_lead"] * length,
            None if s_b is None else s_b + params["end_lead"] * length)


def ramps(s: np.ndarray, turns: list[tuple], params: dict,
          v_start: float | None, stop: bool) -> dict[str, np.ndarray]:
    """Steps 2-3 in v^2: cruise, each turn's plateau with its ramps, the launch and the stop."""
    cruise = (params["cruise_kmh"] / 3.6) ** 2
    brake, rise = 2 * params["brake_mps2"], 2 * params["launch_mps2"]
    out = {"cruise": np.full(len(s), cruise)}
    for k, (start, end, *kmh) in enumerate(turns):
        plateau = ((kmh[0] if kmh else params["plateau_kmh"]) / 3.6) ** 2
        w = np.where(s < start, plateau + brake * (start - s), plateau)
        if end is not None:
            w = np.where(s > end, plateau + rise * (s - end), w)
        out[f"turn {k + 1}"] = w
    if v_start is not None:
        out["launch"] = v_start ** 2 + rise * (s - s[0])
    if stop:
        out["stop"] = 2 * params["stop_decel_mps2"] * (s[-1] - s)
    return out


@dataclass
class Corner:
    s: float                 # where the two pieces meet
    w: float                 # v² there
    before: float            # slope of v²(s) before = 2 × acceleration
    after: float
    transition: str          # e.g. "accelerating_braking"
    jerk: float              # m/s³, inf: left a step


def _kind(slope: float, w: float = np.inf) -> str:
    if w < STANDSTILL_MPS ** 2:
        return "standstill"
    if slope > 2 * STILL_MPS2:
        return "accelerating"
    return "braking" if slope < -2 * STILL_MPS2 else "constant"


def rule_jerk(params: dict, transition: str, into_stop: bool) -> float:
    """The jerk a transition is rounded with (inf: a step)."""
    rounded = transition in ROUNDED or (into_stop and transition.endswith("_braking"))
    return float(params["jerk_mps3"]) if rounded else np.inf


def corners(s: np.ndarray, w: np.ndarray, params: dict, into_stop: np.ndarray) -> list[Corner]:
    """Step 5: where the straight pieces of v²(s) meet, with their transition and its jerk
    (`into_stop`: per point, the stop is the lowest piece)."""
    slope = np.diff(w) / np.diff(s)
    bend = np.flatnonzero(np.abs(np.diff(slope)) > 1e-6)
    found, i = [], 0
    while i < len(bend):
        j = i
        while j + 1 < len(bend) and bend[j + 1] == bend[j] + 1:
            j += 1
        k0, k1 = bend[i], bend[j] + 1               # last interval of the earlier piece, first after
        m0, m1 = slope[k0], slope[k1]
        w0, w1 = w[k0], w[k1]
        # where the two lines meet
        at = (w1 - w0 + m0 * s[k0] - m1 * s[k1]) / (m0 - m1) if m0 != m1 else s[k1]
        meet = w0 + m0 * (at - s[k0])
        kinds = (_kind(m0, max(w0, meet)), _kind(m1, max(meet, w[min(k1 + 1, len(w) - 1)])))
        if kinds[0] != kinds[1]:
            name = f"{kinds[0]}_{kinds[1]}"
            stop = bool(into_stop[min(k1 + 1, len(s) - 1)])
            found.append(Corner(float(at), float(meet), float(m0), float(m1),
                                name.replace("_braking", "_stopping") if stop else name,
                                rule_jerk(params, name, stop)))
        i = j + 1
    return found


def _speed(w: float) -> float:
    return max(np.sqrt(max(w, 0.0)), MIN_SPEED_MPS)


def backward_pass(s: np.ndarray, w: np.ndarray, found: list[Corner]) -> np.ndarray:
    """Where a braking ends: the deceleration eases out at the corner's jerk, starting earlier."""
    w = w.copy()
    ds = np.diff(s)
    for c in found:
        if not (c.before < 0 <= c.after and np.isfinite(c.jerk)):
            continue
        i = int(np.searchsorted(s, c.s))                # first point at or after the corner
        accel = 0.0
        while i > 0:
            k = i - 1
            accel = max(accel - c.jerk * ds[k] / _speed(w[i]), c.before / 2)
            eased = w[i] - 2 * ds[k] * accel
            # done once the transition is complete and the eased curve is back on the limit
            if eased >= w[k] and accel <= c.before / 2:
                break
            w[k] = min(eased, w[k])
            i = k
    return w


def forward_pass(s: np.ndarray, w: np.ndarray, found: list[Corner], params: dict) -> np.ndarray:
    """Where a rise starts: the acceleration builds up at the rise jerk from the corner on."""
    jerk = rule_jerk(params, "constant_accelerating", False)
    if not np.isfinite(jerk):
        return w
    w = w.copy()
    ds = np.diff(s)
    for c in found:
        if not (c.after > 0 and c.transition.split("_")[0] in ("constant", "braking")):
            continue
        i = max(int(np.searchsorted(s, c.s)) - 1, 0)    # last point at or before the corner
        accel = 0.0
        while i < len(s) - 1:
            accel = min(accel + jerk * ds[i] / _speed(w[i]), c.after / 2)
            eased = w[i] + 2 * ds[i] * accel
            # done once the transition is complete and the eased curve is back on the limit
            if eased >= w[i + 1] and accel >= c.after / 2:
                break
            w[i + 1] = min(eased, w[i + 1])
            i += 1
    return w


def round_falls(s: np.ndarray, w: np.ndarray, params: dict, into_stop: np.ndarray,
                found: list[Corner]) -> np.ndarray:
    """Each remaining fall in acceleration rounded into a ramp at its jerk (moving average of
    the two lines over L = |da| v / j)."""
    ds = np.diff(s)
    accel = np.diff(w) / (2 * ds)
    steps = np.flatnonzero(np.diff(accel) < -FALL_STEP_MPS2)
    groups = np.split(steps, np.flatnonzero(np.diff(steps) > LINE_OFFSET) + 1) if len(steps) else []
    out = w.copy()
    for g in groups:
        # lines a few intervals either side of the step
        k0, k1 = max(g[0] - LINE_OFFSET, 0), min(g[-1] + 1 + LINE_OFFSET, len(accel) - 1)
        m0, m1 = 2 * accel[k0], 2 * accel[k1]
        sc = (w[k1] - w[k0] + m0 * s[k0] - m1 * s[k1]) / (m0 - m1)
        wc = w[k0] + m0 * (sc - s[k0])
        stop = bool(into_stop[min(k1 + 1, len(s) - 1)])
        name = f"{_kind(m0)}_{_kind(m1)}"
        jerk = rule_jerk(params, name, stop)
        if not np.isfinite(jerk):
            continue
        found.append(Corner(float(sc), float(wc), float(m0), float(m1),
                            name.replace("_braking", "_stopping") if stop else name, jerk))
        length = (m0 - m1) / 2 * _speed(wc) / jerk
        x = s - sc
        near = np.abs(x) < length / 2
        rounded = wc + m0 * x[near] - (m0 - m1) * (x[near] + length / 2) ** 2 / (2 * length)
        out[near] = np.minimum(out[near], rounded)
    return out


@dataclass
class Built:
    ramps: dict[str, np.ndarray]     # step 3, v² per piece
    base: np.ndarray                 # step 4, v²
    corners: list[Corner]            # step 5, of the base limit
    falls: list[Corner]              # step 6, the falls as rounded (some moved by the passes)
    v: np.ndarray                    # step 6, m/s


def build(s: np.ndarray, plateaus: list[tuple], params: dict,
          v_start: float | None, stop: bool) -> Built:
    """Steps 2-6 on the distances `s` from the plateaus (start, end or None)."""
    pieces = ramps(s, plateaus, params, v_start, stop)
    stack = np.vstack(list(pieces.values()))
    base = stack.min(axis=0)
    into_stop = np.array(list(pieces))[stack.argmin(axis=0)] == "stop"
    found = corners(s, base, params, into_stop)
    if stop:                        # the stop ends at the path end, past which nothing is drawn
        found.append(Corner(float(s[-1]), 0.0, -2 * params["stop_decel_mps2"], 0.0,
                            "braking_standstill", rule_jerk(params, "braking_standstill", False)))
    falls: list[Corner] = []
    eased = forward_pass(s, backward_pass(s, base, found), found, params)
    w = round_falls(s, eased, params, into_stop, falls)
    return Built(pieces, base, found, falls, np.sqrt(np.clip(w, 0.0, None)))


class SpeedProfile:
    def __init__(self, path: Path, cfg: SpeedProfileConfig, params: dict,
                 v_start: float | None = 0.0) -> None:
        """`v_start`: the speed at the path start, from which the profile launches (None: no
        launch, the profile starts at its limit)."""
        kappa = np.abs(path.curvature)
        self.turns = turn_extents(path.s, kappa, params)
        self.turn_kmh = [plateau_kmh(params, float(kappa[a:(b if b is not None else len(kappa))
                                                         + 1].max()))
                         for a, b in self.turns]
        plateaus = [(*plateau_span(path.s[a], None if b is None else path.s[b], path.s[-1],
                                   params), kmh)
                    for (a, b), kmh in zip(self.turns, self.turn_kmh)]
        self.built = build(path.s, plateaus, params, v_start, cfg.stop_at_end)
        self.ramps, self.base, self.corners = self.built.ramps, self.built.base, self.built.corners
        self.falls = self.built.falls

    @property
    def static(self) -> np.ndarray:
        """The profile at every path point (m/s)."""
        return self.built.v
