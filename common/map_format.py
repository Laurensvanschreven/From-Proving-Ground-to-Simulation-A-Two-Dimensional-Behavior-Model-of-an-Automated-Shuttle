"""Processed map format, written by preprocessing: lanes (driving, sidewalk, curb, ...),
junctions and parking spaces, in local meters."""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Connection:
    """A link to a neighboring lane. `direction` says which way the neighbor is traversed:
    "Forward" along its geometry, "Backward" against it."""
    lane_id: str
    direction: str


@dataclass(frozen=True)
class Lane:
    lane_id: str
    lane_type: str               # "Driving", "Curb", "Sidewalk", "Restricted", ...
    centerline: np.ndarray       # (n, 2)
    left: np.ndarray             # (m, 2) left boundary, same direction as the centerline
    right: np.ndarray            # (k, 2) right boundary, same direction as the centerline
    successors: tuple[Connection, ...]
    predecessors: tuple[Connection, ...]
    travel_direction: str        # "Forward", "Backward" or "Undirected"


@dataclass(frozen=True)
class Junction:
    junction_id: str
    outlines: tuple[np.ndarray, ...]   # one (n, 2) outer ring per polygon
    lane_ids: tuple[str, ...]


@dataclass(frozen=True)
class ParkingSpace:
    """One parking bay."""
    space_id: str
    outline: np.ndarray          # (n, 2) closed ring
    entry: np.ndarray            # (2,) where a vehicle enters the bay


@dataclass(frozen=True)
class Gate:
    """Where a lane enters a junction: its stop line."""
    gate_id: str
    lane_id: str                 # the lane through the junction it opens
    line: np.ndarray             # (2, 2) its two ends
    turn: str                    # "Straight", "Left", "Right", "UTurnRight"


@dataclass(frozen=True)
class CityMap:
    lanes: dict[str, Lane]
    junctions: dict[str, Junction]
    parking_spaces: dict[str, ParkingSpace]
    gates: dict[str, Gate] = field(default_factory=dict)

    def lanes_of_type(self, *lane_types: str) -> list[Lane]:
        return [lane for lane in self.lanes.values() if lane.lane_type in lane_types]
