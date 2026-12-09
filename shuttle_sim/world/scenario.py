"""Load a processed scenario from its split; start and goal at the point without side slip."""
import dataclasses
import functools

from common.params import load_params
from common.scenario import Scenario, no_slip_point
from preprocessing.recordings.pipeline import load_cached
from preprocessing.recordings.splits import recordings_in, split_of


class WrongSplitError(Exception):
    """Raised when a scenario is asked for from a split it is not in."""


# parts of the validation split, reported apart: runs with a vehicle, runs with a VRU
PARTS = {"validation_vehicles": ("validation", False), "validation_vrus": ("validation", True)}


def with_vru(name: str) -> bool:
    """Whether the run's other road user is a pedestrian or cyclist dummy."""
    return name.split("/")[0].startswith(("pedestrian", "cyclist"))


def in_split(name: str, split: str) -> bool:
    """Whether `name` belongs to `split` ("calibration", "validation") or to a part of it."""
    base, vru = PARTS.get(split, (split, None))
    return split_of(name) == base and (vru is None or with_vru(name) == vru)


def load_scenario(name: str, split: str) -> Scenario:
    if not in_split(name, split):
        raise WrongSplitError(f"{name} is not in the {split} split")
    scenario = load_cached(name)
    behind = load_params("vehicle")["no_slip_behind_gps_m"]
    return dataclasses.replace(scenario, start=no_slip_point(scenario.start, behind),
                               goal=no_slip_point(scenario.goal, behind))


def list_scenarios(split: str) -> list[str]:
    """Names of the scenarios in a split ("calibration", "validation"), as fixed in
    splits.json, or in a part of the validation split (PARTS)."""
    base, vru = PARTS.get(split, (split, None))
    return [n for n in recordings_in(base) if vru is None or with_vru(n) == vru]


MIN_COVERED = 0.5


def data_gap(scenario) -> str | None:
    """Why the scenario's other road users do not cover the drive, or None."""
    ego = scenario.recorded_ego
    span = ego.t[-1] - ego.t[0]
    if not scenario.agents:
        return "no other road user in the data"
    covered = 0.0
    for agent in scenario.agents:
        t = agent.track.t
        covered = max(covered, (min(t[-1], ego.t[-1]) - max(t[0], ego.t[0])) / max(span, 1e-9))
    if covered < MIN_COVERED:
        return (f"other road user in the data for only {max(covered, 0.0):.0%} of the shuttle's "
                f"drive (less than {MIN_COVERED:.0%})")
    return None


# left out of fitting and evaluation
EXCLUDED_CATEGORIES = {
    "vehicle_with_pallet": "pallet run",
    "vehicle_with_2_pallet": "pallet run",
    "vehicle_following_with_pallet": "pallet run",
    "vehicle_following_with_2_pallet": "pallet run",
}
EXCLUDED_RUNS = {
    "yield_wo_any_object_right_earlier_arriving_vehicle_057":
        "other vehicle missing during the interaction (GPS stops 1.3 s after the launch)",
    "yield_wo_any_object_right_055":
        "other vehicle missing during the interaction (recording ends before the emergency brake)",
}


@functools.lru_cache(maxsize=None)
def excluded(name: str) -> str | None:
    """Why a run is left out, or None."""
    category, run = name.split("/")
    by_hand = EXCLUDED_CATEGORIES.get(category) or EXCLUDED_RUNS.get(run)
    if by_hand:
        return by_hand
    try:
        return data_gap(load_scenario(name, split_of(name)))
    except FileNotFoundError:
        return "not in the cache"


def usable(split: str) -> list[str]:
    """The runs of a split used for fitting or evaluation."""
    return [n for n in list_scenarios(split) if not excluded(n)]
