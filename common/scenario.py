"""Processed scenario format, written by preprocessing: the recorded shuttle, its start and
goal, and the other road users. SI units, local frame."""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class Track:
    """A trajectory over time: recorded, replayed or predicted."""
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    speed: np.ndarray
    accel: np.ndarray | None = None      # logged forward acceleration, where recorded
    altitude: np.ndarray | None = None   # logged GPS altitude [m], where recorded
    pitch: np.ndarray | None = None      # logged pitch [rad], nose up positive, where recorded
    slip: np.ndarray | None = None       # logged slip angle at the GPS point [rad]: direction of
                                         # travel minus heading, anticlockwise positive
    yaw_rate: np.ndarray | None = None   # logged yaw rate [rad/s], anticlockwise positive

    def subset(self, keep) -> "Track":
        """The samples selected by `keep` (a mask or a slice)."""
        def part(values):
            return None if values is None else values[keep]

        return Track(self.t[keep], self.x[keep], self.y[keep], self.yaw[keep], self.speed[keep],
                     part(self.accel), part(self.altitude), part(self.pitch), part(self.slip),
                     part(self.yaw_rate))


@dataclass(frozen=True)
class Agent:
    """Another road user in the scenario, with its recorded track."""
    agent_id: str
    kind: str                # "vehicle", "pedestrian", "cyclist"
    length_m: float
    width_m: float
    track: Track


@dataclass(frozen=True)
class Scenario:
    """One recorded run, as processed by preprocessing. Poses are the ego's GPS point, as recorded
    (params/vehicle gps_ahead_of_center_m: where it sits on the body); time 0 is the ego's
    launch."""
    name: str                # e.g. "intersection_yield_right/yield_wo_any_object_right_045"
    split: str               # "calibration" or "validation"
    start: Pose
    goal: Pose               # where the shuttle was going (preprocessing/recordings/goals.py)
    goal_from: str | None    # the run whose end the goal is; None: this run's own end
    recorded_ego: Track      # from the launch to the first standstill (or the recording's end)
    recorded_end: Pose       # where the recorded ego stopped
    agents: tuple[Agent, ...]
    note: str = ""           # what the recording lacks, where it matters (pipeline.NOTES)
    goal_line: np.ndarray | None = None   # (n, 2) GPS points from recorded_end on to the goal,
                                          # along the runs that set it; empty: goal_from None


def no_slip_point(pose: Pose, behind_m: float) -> Pose:
    """The vehicle model's reference point, the point of the body without side slip, `behind_m`
    (params/vehicle no_slip_behind_gps_m) behind a recorded pose, which is the GPS point."""
    return Pose(pose.x - behind_m * np.cos(pose.yaw), pose.y - behind_m * np.sin(pose.yaw),
                pose.yaw)


def center_ahead_of_reference_m(vehicle: dict) -> float:
    """How far the body center lies ahead of the model's reference point: the reference point lies
    no_slip_behind_gps_m behind the GPS point, which lies gps_ahead_of_center_m ahead of the body
    center."""
    return vehicle["no_slip_behind_gps_m"] - vehicle["gps_ahead_of_center_m"]


def body_centers(track: Track, gps_ahead_m: float) -> Track:
    """A recorded track (the GPS point) moved to the body center, `gps_ahead_m` behind it."""
    return replace(track, x=track.x - gps_ahead_m * np.cos(track.yaw),
                   y=track.y - gps_ahead_m * np.sin(track.yaw))
