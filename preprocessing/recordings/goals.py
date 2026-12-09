"""Where each run was going: the goal reconstructed from runs that drive the same line further."""
import math

import numpy as np

from common.geometry import arclength, points_at, project
from common.scenario import Pose, Track

TOLERANCE_M = 1.5
HEADING_DEG = 30.0
SAME_START_M = 15.0      # two runs starting this close are the same trip
MIN_OVERLAP_M = 20.0     # a continuation shares this much of the drive (a shorter one: all) ...
MIN_FURTHER_M = 5.0      # ... and goes at least this much further
STEP_M = 1.0             # the drive is checked every STEP_M
FINAL_S = 10.0           # the braking before a stop: its last FINAL_S
TURNAROUND_DEG = 150.0   # a drive turns round when its heading changes this much ...
TURNAROUND_M = 40.0      # ... within this distance
TURN_START_DEG = 5.0     # the turnaround starts where the heading first leaves the road's
SNAP_M = 2.0             # a pose on a lane: well inside the route search's snap (3 m), whose
                         # lane graph splits the lanes a little differently ...
SNAP_DEG = TURN_START_DEG  # ... and following it, not yet turning off it (parallel_077's
                           # recording ends turning into the turnaround, 27° off its lane)


def _xy(track: Track) -> np.ndarray:
    return np.column_stack([track.x, track.y])


def continuation(drive: Track, other: Track) -> tuple[float, float] | None:
    """(distance between the two starts, how far `other` goes on past the drive's end), or None
    when `other` does not continue `drive`. The part of the drive before `other` starts is not
    checked: a run that started further back still drove the same line."""
    a, b = _xy(drive), _xy(other)
    # before `other` starts: behind its start along its heading
    ahead = np.array([math.cos(other.yaw[0]), math.sin(other.yaw[0])])
    along = arclength(a)
    checks = np.arange(0.0, along[-1] + STEP_M / 2, STEP_M)
    yaw = np.interp(checks, along, drive.yaw)
    overlap = 0
    for point, heading in zip(points_at(a, checks), yaw):
        distance, s, other_heading = project(b, point)
        if np.dot(point - b[0], ahead) < 0:
            continue                                   # before `other` starts
        turn = abs(math.remainder(other_heading - heading, 2 * math.pi))
        if distance > TOLERANCE_M or turn > math.radians(HEADING_DEG):
            return None
        overlap += 1
    further = arclength(b)[-1] - project(b, a[-1])[1]
    if overlap < min(MIN_OVERLAP_M, along[-1]) / STEP_M or further < MIN_FURTHER_M:
        return None
    return float(np.linalg.norm(a[0] - b[0])), float(further)


def before_turnaround(track: Track) -> Track:
    """The drive up to where it starts to turn round, or all of it if it never does."""
    s = arclength(_xy(track))
    yaw = np.unwrap(track.yaw)
    for k in range(len(s)):
        back = np.flatnonzero(s >= s[k] - TURNAROUND_M)[0]
        if abs(yaw[k] - yaw[back]) > math.radians(TURNAROUND_DEG):
            start = back + int(np.flatnonzero(
                np.abs(yaw[back:k] - yaw[back]) > math.radians(TURN_START_DEG))[0])
            return track.subset(slice(0, max(start, 2)))
    return track


def directed_lanes(city_map) -> list[np.ndarray]:
    """The centerlines of the driving lanes in their direction of travel (the one-way ones: the
    route search does not snap onto two-way lanes)."""
    out = []
    for lane in city_map.lanes.values():
        c = np.asarray(lane.centerline, dtype=float)
        if lane.lane_type != "Driving" or len(c) < 2 or lane.travel_direction == "Undirected":
            continue
        out.append(c[::-1] if lane.travel_direction == "Backward" else c)
    return out


def on_lanes(track: Track, lanes: list[np.ndarray]) -> Track:
    """The drive up to its last pose on a lane (within SNAP_M, heading within SNAP_DEG)."""
    xy = _xy(track)
    near = [c for c in lanes if np.min(np.hypot(*(c - xy[-1]).T)) < 100.0]
    for k in range(len(xy) - 1, 1, -5):                  # every fifth sample, from the end back
        for c in near:
            distance, _, heading = project(c, xy[k])
            turn = abs(math.remainder(heading - track.yaw[k], 2 * math.pi))
            if distance <= SNAP_M and turn <= math.radians(SNAP_DEG):
                return track.subset(slice(0, k + 1))
    return track


def end_pose(track: Track) -> Pose:
    return Pose(float(track.x[-1]), float(track.y[-1]), float(track.yaw[-1]))


def continued_by(name: str, drives: dict[str, Track]) -> str | None:
    """The run whose end is the next goal of run `name`: the one going furthest among those that
    continue it, preferring the same trip; None when no run continues it."""
    found = {other: c for other, track in drives.items() if other != name
             for c in [continuation(drives[name], track)] if c is not None}
    pool = {k: c for k, c in found.items() if c[0] <= SAME_START_M} or found
    return max(pool, key=lambda k: pool[k][1]) if pool else None


def goal_line(name: str, next_run: dict[str, str | None], trips: dict[str, Track],
              last_trip: Track) -> np.ndarray:
    """The line from where run `name` ends to its goal, (n, 2) GPS points, empty when the goal is
    its own end: along the continuations goal_run follows, each from where the line so far ends
    (projected onto it) on; `last_trip` is the last continuation as cut for the goal (on_lanes)."""
    line, end = [], np.array([trips[name].x[-1], trips[name].y[-1]])
    seen, run = {name}, name
    while next_run.get(run) is not None and next_run[run] not in seen:
        run = next_run[run]
        seen.add(run)
        xy = _xy(last_trip if run == goal_run(name, next_run) else trips[run])
        _, s_end, _ = project(xy, end)
        rest = xy[arclength(xy) > s_end]
        if len(rest):
            line.append(rest)
            end = rest[-1]
    return np.vstack(line) if line else np.empty((0, 2))


def goal_run(name: str, next_run: dict[str, str | None]) -> str:
    """The run whose end is the goal: follows the continuations as far as they go, as a run that
    continues another may itself have stopped early."""
    seen = {name}
    while next_run.get(name) is not None and next_run[name] not in seen:
        name = next_run[name]
        seen.add(name)
    return name


def final_braking(track: Track) -> float:
    """Largest deceleration [m/s²] in the last FINAL_S of a drive. The recorded normal stops
    stay below 1 m/s², the emergency brakes reach 3.5-5 m/s²."""
    last = track.t >= track.t[-1] - FINAL_S
    return float(-np.gradient(track.speed, track.t)[last].min())


HARD_BRAKING_MPS2 = 2.0  # a stop with braking harder than this is an emergency brake
QUEUE_AHEAD_M = 12.0     # a vehicle standing this close ahead in the shuttle's lane ...
QUEUE_BESIDE_M = 2.6     # ... (its center this close beside the shuttle's line) ...
STANDING_MPS = 2.0       # ... and slower than this (walking pace; a leader still creeping as the
                         # shuttle stops: vehicle_following_001 at 0.58 m/s) holds it up
JUNCTION_BEFORE_M = 6.0  # the front this close before a junction area (not in it): it gives way


def stop_kind(ego: Track, others: list[Track], junctions: list, front_m: float) -> str:
    """Why the drive ends: emergency brake, behind a vehicle, before a junction, or terminal."""
    if final_braking(ego) > HARD_BRAKING_MPS2:
        return "emergency brake"
    x, y, h = float(ego.x[-1]), float(ego.y[-1]), float(ego.yaw[-1])
    c, s = math.cos(h), math.sin(h)
    t_end = float(ego.t[-1])
    for track in others:
        if not track.t[0] <= t_end <= track.t[-1]:
            continue
        dx = float(np.interp(t_end, track.t, track.x)) - x
        dy = float(np.interp(t_end, track.t, track.y)) - y
        ahead, beside = dx * c + dy * s, -dx * s + dy * c
        if (0.0 < ahead <= QUEUE_AHEAD_M and abs(beside) <= QUEUE_BESIDE_M
                and float(np.interp(t_end, track.t, track.speed)) < STANDING_MPS):
            return "behind a vehicle"
    if not any(j.contains_point((x, y)) for j in junctions):
        for d in np.arange(0.0, JUNCTION_BEFORE_M + 1e-9, 0.25):
            p = (x + (front_m + d) * c, y + (front_m + d) * s)
            if any(j.contains_point(p) for j in junctions):
                return "before a junction"
    return "terminal"
