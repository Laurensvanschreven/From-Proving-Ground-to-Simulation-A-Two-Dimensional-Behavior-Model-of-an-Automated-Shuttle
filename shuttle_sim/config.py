"""Run settings. Fitted values live in params/."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RatesConfig:
    physics_hz: float = 20.0
    control_hz: float = 5.0


@dataclass(frozen=True)
class RouteConfig:
    # pose to lane: within distance, heading and tie of the nearest
    snap_distance_m: float = 3.0
    snap_heading_deg: float = 45.0
    snap_tie_m: float = 0.5


@dataclass(frozen=True)
class PathConfig:
    spacing_m: float = 0.1
    projection_back_m: float = 0.5
    projection_margin_m: float = 1.0
    # easing between the start/goal pose and the lane
    ease_max_curvature: float = 0.010
    ease_min_m: float = 5.0
    ease_straight_deg: float = 10.0


@dataclass(frozen=True)
class SmoothingConfig:
    curvature_fraction: float = 0.95     # of the largest steerable curvature
    final_shift_m: float = 0.05


@dataclass(frozen=True)
class SpeedProfileConfig:
    stop_at_end: bool = True


@dataclass(frozen=True)
class MpcConfig:
    steps_s: tuple[float, ...] = (0.2,) * 50

    @property
    def horizon_steps(self) -> int:
        return len(self.steps_s)


# interaction modules that can be switched off (SimConfig.off)
SAFETY_FEATURES = ("emergency", "slowdown", "following", "junction")


@dataclass(frozen=True)
class SimConfig:
    rates: RatesConfig = field(default_factory=RatesConfig)
    route: RouteConfig = field(default_factory=RouteConfig)
    path: PathConfig = field(default_factory=PathConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    speed_profile: SpeedProfileConfig = field(default_factory=SpeedProfileConfig)
    mpc: MpcConfig = field(default_factory=MpcConfig)
    max_time_s: float = 200.0
    after_emergency_stop_s: float = 10.0    # run ends this long after an emergency stop
    stopped_behind_s: float = 10.0          # or this long stopped behind a parked leader
    live_view: bool = False
    off: tuple[str, ...] = ()
