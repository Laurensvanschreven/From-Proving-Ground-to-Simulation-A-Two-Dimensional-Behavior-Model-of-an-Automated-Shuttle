"""Responses to other road users, recorded against simulated drive: the following gap, and the
interaction stops (decision and position). Both drives are placed along the recorded path, so
"leader" and "in the way" follow one rule."""
import math

import numpy as np
from scipy.spatial import cKDTree

from common.geometry import arclength
from evaluation.ttc import boxes, overlapping
from shuttle_sim.world.agents import ReplayedAgents

GRID_S = 0.1
LOOK_M = 30.0               # a road user in the way: in the corridor up to this ahead
ALIGNED_DEG = 45.0          # a leader: heading within this of the path
MIN_FOLLOW_S = 3.0          # following: at least this long behind the same leader in both
STAND_MPS, STAND_MIN_S = 0.3, 1.0   # a standstill
STOP_AHEAD_M, STOP_NEAR_M = 25.0, 30.0   # a stop's road user: ahead in the way, or moving near
MATCH_M = 15.0              # stops for the same road user this close along the path are one
GRACE_S = 2.0               # a stop may start this long after the scored drive


class Corridor:
    """The recorded body-center path, continued straight past its end."""

    def __init__(self, xy: np.ndarray, width: float, length: float) -> None:
        s = arclength(xy)
        dense = np.arange(0.0, s[-1], 0.1)
        self.xy = np.column_stack([np.interp(dense, s, xy[:, 0]), np.interp(dense, s, xy[:, 1])])
        back = self.xy[-1] - self.xy[max(len(self.xy) - 20, 0)]
        direction = back / max(np.hypot(*back), 1e-9)
        extra = np.arange(0.1, LOOK_M + length, 0.1)
        self.xy = np.vstack([self.xy, self.xy[-1] + extra[:, None] * direction])
        self.s = np.r_[dense, dense[-1] + extra]
        self.tree = cKDTree(self.xy)
        heading = np.arctan2(np.gradient(self.xy[:, 1]), np.gradient(self.xy[:, 0]))
        self.heading = np.unwrap(heading)

    def along(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(arc length, distance to the path) of points."""
        d, i = self.tree.query(points)
        return self.s[i], d


def angle_diff(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.hypot(*(p - (a + t[:, None] * ab)).T)


def box_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Clearance between two boxes, 0 where they overlap."""
    if overlapping(a[None], b[None])[0]:
        return 0.0
    return float(min(min(seg_dist(a, b[i], b[(i + 1) % 4]).min() for i in range(4)),
                     min(seg_dist(b, a[i], a[(i + 1) % 4]).min() for i in range(4))))


class Scene:
    """The road users at every grid time, placed along the corridor."""

    def __init__(self, scenario, rec: np.ndarray, vehicle: dict) -> None:
        self.length, self.width = vehicle["length_m"], vehicle["width_m"]
        self.corridor = Corridor(rec[np.isfinite(rec[:, 1]), 1:3], self.width, self.length)
        self.t = rec[:, 0]
        agents = ReplayedAgents(scenario.agents)
        self.states = []
        for t in self.t:
            here = []
            for a in agents.at(float(t)):
                p = a.pose
                box = boxes(p.x, p.y, p.yaw, a.length_m, a.width_m)
                s, d = self.corridor.along(np.vstack([box, (box + np.roll(box, 1, axis=0)) / 2,
                                                      box.mean(axis=0)]))
                here.append(dict(id=a.agent_id, box=box, yaw=p.yaw, speed=a.speed, s=s, d=d))
            self.states.append(here)

    def in_way(self, a: dict, s0: float) -> float | None:
        """Gap from the front (center at s0) to a road user in the corridor ahead, else None."""
        front = self.length / 2
        inside = (a["d"] < self.width / 2) & (a["s"] > s0) & (a["s"] < s0 + front + LOOK_M)
        return max(float(a["s"][inside].min() - s0 - front), 0.0) if inside.any() else None

    def heading(self, s: float) -> float:
        return float(np.interp(s, self.corridor.s, self.corridor.heading))


def series(scene: Scene, drive: np.ndarray) -> dict:
    """Per grid sample: arc length, and the leader's id and gap."""
    n = len(drive)
    s = np.full(n, np.nan)
    ok = np.isfinite(drive[:, 1])
    if ok.any():
        s[ok] = scene.corridor.along(drive[ok, 1:3])[0]
    leader, gap = np.full(n, None, dtype=object), np.full(n, np.nan)
    for k in np.flatnonzero(ok):
        best = (None, math.inf)
        for a in scene.states[k]:
            g = scene.in_way(a, s[k])
            if (g is not None and angle_diff(a["yaw"], scene.heading(float(a["s"].min())))
                    < math.radians(ALIGNED_DEG) and g < best[1]):
                best = (a["id"], g)
        leader[k], gap[k] = best[0], best[1] if best[0] else np.nan
    return dict(t=drive[:, 0], v=np.nan_to_num(drive[:, 4]), s=s, leader=leader, gap=gap)


def standstills(t: np.ndarray, v: np.ndarray) -> list[tuple[int, int, bool]]:
    """(first, last index, final) of every standstill after the drive first moved."""
    moving = np.flatnonzero(v >= STAND_MPS)
    if not len(moving):
        return []
    out, start = [], None
    for i in range(moving[0], len(t)):
        if v[i] < STAND_MPS and start is None:
            start = i
        elif v[i] >= STAND_MPS and start is not None:
            if t[i] - t[start] >= STAND_MIN_S:
                out.append((start, i - 1, False))
            start = None
    if start is not None and t[-1] - t[start] >= STAND_MIN_S - 1e-9:
        out.append((start, len(t) - 1, True))
    return out


def stop_cause(scene: Scene, drive: np.ndarray, s: np.ndarray, k: int) -> str | None:
    """The road user a standstill at index k is for: the nearest in the way ahead, or else the
    nearest moving one close by."""
    states = scene.states[k]
    ahead = [(g, a["id"]) for a in states if (g := scene.in_way(a, s[k])) is not None
             and g <= STOP_AHEAD_M]
    if ahead:
        return min(ahead)[1]
    own = boxes(drive[k, 1], drive[k, 2], drive[k, 3], scene.length, scene.width)
    lo, hi = max(k - 30, 0), min(k + 30, len(scene.states) - 1)
    moving = {a["id"] for j in range(lo, hi + 1) for a in scene.states[j] if a["speed"] > 0.5}
    near = [(box_gap(own, a["box"]), a["id"]) for a in states if a["id"] in moving]
    near = [x for x in near if x[0] <= STOP_NEAR_M]
    return min(near)[1] if near else None


def interaction_stops(scene: Scene, drive: np.ndarray, ser: dict, t_end: float) -> list[dict]:
    """Standstills for a road user, starting by t_end (+ GRACE_S)."""
    out = []
    for i, _, _ in standstills(ser["t"], ser["v"]):
        if ser["t"][i] > t_end + GRACE_S + 1e-9:
            continue
        cause = stop_cause(scene, drive, ser["s"], i)
        if cause:
            out.append(dict(s=float(ser["s"][i]), cause=cause))
    return out


def compare(scenario, rec: np.ndarray, sim: np.ndarray, t_end: float, vehicle: dict) -> dict:
    """`rec`, `sim`: (t, x, y, yaw, speed) of the body center on one grid, past t_end."""
    scene = Scene(scenario, rec, vehicle)
    r_full, s_full = series(scene, rec), series(scene, sim)
    stops_rec = interaction_stops(scene, rec, r_full, t_end)
    stops_sim = interaction_stops(scene, sim, s_full, t_end)
    inside = rec[:, 0] <= t_end + 1e-9
    r, s = ({k: v[inside] for k, v in x.items()} for x in (r_full, s_full))
    out = dict(stops_rec=bool(stops_rec), stops_sim=bool(stops_sim))
    same = (r["leader"] == s["leader"]) & np.array([x is not None for x in r["leader"]])
    if same.sum() * GRID_S >= MIN_FOLLOW_S:
        out["gap_diff_m"] = float(np.median(s["gap"][same]) - np.median(r["gap"][same]))
    pairs = sorted((abs(y["s"] - x["s"]), i, j) for i, x in enumerate(stops_rec)
                   for j, y in enumerate(stops_sim)
                   if x["cause"] == y["cause"] and abs(y["s"] - x["s"]) <= MATCH_M)
    used_r, used_s, ds = set(), set(), []
    for _, i, j in pairs:
        if i not in used_r and j not in used_s:
            used_r.add(i), used_s.add(j)
            ds.append(stops_sim[j]["s"] - stops_rec[i]["s"])
    out["stop_diffs_m"] = ds
    return out
