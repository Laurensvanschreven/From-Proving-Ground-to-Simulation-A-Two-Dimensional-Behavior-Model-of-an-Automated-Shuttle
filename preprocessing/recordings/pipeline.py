"""Turn every recording into a cached scenario: read, find launch and stop, cut, set the goal."""
import os

import numpy as np
from matplotlib.path import Path as MplPath

from common import cache
from common.params import load_params
from common.paths import SCENARIO_CACHE_DIR
from common.scenario import Agent, Pose, Scenario, Track
from common.map_format import CityMap
from preprocessing.recordings.goals import (before_turnaround, continued_by, directed_lanes,
                                            end_pose, goal_line, goal_run, on_lanes, stop_kind)
from preprocessing.recordings.read import read_recording, smooth
from preprocessing.recordings.splits import (HELD_OUT, SPLITS, SPLITS_PATH, recording_path,
                                             recordings_in)
from preprocessing.recordings.sync import (cut, drive_end, fill_launch, launch, motion_start,
                                           parked, split_at_gaps)

PIPELINE_VERSION = 26
NOTES = {   # runs whose recording misses the interaction; kept, but not for fitting reactions
    "intersection_yield_earlier_arriving_vehicle_right/"
    "yield_wo_any_object_right_earlier_arriving_vehicle_057":
        "other vehicle not recorded during the interaction: its GPS stops 1.3 s after the "
        "launch while it waits 50 m from junction 1099; the shuttle slows to 0.2 m/s mid-turn "
        "at 24 s, most likely for it",
}
# the other vehicle, a Nissan Navara D23 double cab: overall length, width without mirrors
# (Nissan UK brochure, April 2018, p. 26, https://www.nissan-cdn.net/content/dam/Nissan/gb/
# brochures/Vehicles/Nissan_Navara_UK.pdf)
TARGET_LENGTH_M, TARGET_WIDTH_M = 5.33, 1.85
# other road user per category: (kind, length, width) of the adult targets. Pedestrian: front hand
# to back side x shoulder width (ISO 19206-2 Table A.1). Cyclist: total length (ISO 19206-4
# Table A.1) x the rider's shoulder width (ISO 19206-4 Table A.3).
# ISO 19206-2:2018 https://www.iso.org/standard/63992.html,
# ISO 19206-4:2020 https://www.iso.org/standard/70134.html
KINDS = {"pedestrian": ("pedestrian", 0.53, 0.50), "cyclist": ("cyclist", 1.89, 0.50)}
WINDOW_S = 0.5
MOVING_AT_START_MPS = 0.3   # a run with no launch whose shuttle moves this fast at its first
                            # moment is kept from there; the simulation starts it rolling
REBUILD_COMMAND = "python -m preprocessing"


def all_runs() -> dict[str, str]:
    """{run name: split} for every run in the split."""
    return {name: split for split in SPLITS for name in recordings_in(split)}


def scenario_fingerprint() -> str:
    return cache.fingerprint(*(recording_path(n) for n in sorted(all_runs())), SPLITS_PATH,
                             PIPELINE_VERSION)


def scenario_path(name: str) -> str:
    return os.path.join(SCENARIO_CACHE_DIR, name + ".pkl")


def drive(name: str) -> tuple[Track, list[Track], str | None] | None:
    """(ego from launch to the end of its drive, the other vehicle's recorded parts from launch to
    its recording's end, where the other vehicle comes from), times from the launch; None when the
    run has no launch."""
    ego, other, source = read_recording(recording_path(name))
    ego = smooth(ego, WINDOW_S)
    if other is not None and source == "gps":
        other = smooth(other, WINDOW_S)          # the range track is smoothed when it is made
    found = launch(ego.t, ego.speed)
    if found is None and ego.speed[0] > MOVING_AT_START_MPS:
        found = (float(ego.t[0]), None)     # already moving: from the first moment (a rolling start)
    if found is None:
        return None
    t_launch, extrapolated = found
    if extrapolated is False:
        # t = 0 where the shuttle starts to move, not where its speed shows it (0.05 m/s)
        t_launch, _ = motion_start(ego.t, ego.speed, ego.accel, t_launch)
    stop = drive_end(ego, t_launch)
    ego = cut(fill_launch(ego, t_launch) if extrapolated is True else ego, t_launch,
              stop if stop is not None else ego.t[-1])
    parts = split_at_gaps(cut(other, t_launch)) if other is not None else []
    if "static" in name:
        still = parked(parts, 0.0, max([ego.t[-1]] + [p.t[-1] for p in parts]))
        if still is not None:
            parts = [still]
    return ego, parts, source


def start_heading(ego: Track) -> float:
    """The logged heading at the launch (see the module docstring)."""
    return float(ego.yaw[0])


def build_cache(city_map: CityMap) -> tuple[list[Scenario], list[str]]:
    """Process every run, write the cache; returns the scenarios and the runs left out."""
    splits = all_runs()
    drives, others, sources, left_out = {}, {}, {}, []
    for name in splits:
        processed = drive(name)
        if processed is None:
            left_out.append(name)
            continue
        drives[name], others[name], sources[name] = processed
    fingerprint = scenario_fingerprint()
    scenarios = []
    # the validation runs never inform a calibration scenario; they may use every run
    trips = {k: before_turnaround(d) for k, d in drives.items()}
    development = {k: d for k, d in trips.items() if splits[k] not in HELD_OUT}
    next_run = {name: continued_by(name, trips if splits[name] in HELD_OUT else development)
                for name in trips}
    lanes = directed_lanes(city_map)
    junctions = [MplPath(ring) for j in city_map.junctions.values() for ring in j.outlines]
    vehicle = load_params("vehicle")
    front_m = vehicle["gps_ahead_of_center_m"] + vehicle["length_m"] / 2
    for name, ego in drives.items():
        kind = stop_kind(ego, others[name], junctions, front_m)
        last = goal_run(name, next_run) if kind != "terminal" else name
        print(f"  {name:80s} {kind}")
        last_trip = on_lanes(trips[last], lanes)
        goal_pose, goal_from = end_pose(last_trip), (last if last != name else None)
        line = goal_line(name, next_run, trips, last_trip) if kind != "terminal" else np.empty((0, 2))
        # agent id: target, target (range) or target (gps+range)
        agent_id = "target" if sources[name] == "gps" else f"target ({sources[name]})"
        kind, length_m, width_m = next(
            (v for k, v in KINDS.items() if name.startswith(k)),
            ("vehicle", TARGET_LENGTH_M, TARGET_WIDTH_M))
        agents = tuple(Agent(agent_id if k == 0 else f"{agent_id}, part {k + 1}", kind,
                             length_m, width_m, part)
                       for k, part in enumerate(others[name]))
        start = Pose(float(ego.x[0]), float(ego.y[0]), start_heading(ego))
        scenario = Scenario(name, splits[name], start, goal_pose, goal_from, ego, end_pose(ego),
                            agents, NOTES.get(name, ""), line)
        cache.save(scenario_path(name), scenario, fingerprint)
        scenarios.append(scenario)
    return scenarios, left_out


def load_cached(name: str) -> Scenario:
    return cache.load(scenario_path(name), scenario_fingerprint(), REBUILD_COMMAND)
