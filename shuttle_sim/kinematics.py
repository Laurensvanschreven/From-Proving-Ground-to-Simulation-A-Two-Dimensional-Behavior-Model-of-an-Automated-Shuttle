"""Exact motion over one step at constant steering and acceleration, shared by the vehicle
model and the MPC."""
import numpy as np


def traveled(speed: float, accel: float, dt: float) -> tuple[float, float]:
    """Distance traveled and speed at the end of the step; braking stops at zero speed."""
    if accel < 0.0 and speed + accel * dt < 0.0:
        t_moving = speed / -accel
        return speed * t_moving + 0.5 * accel * t_moving ** 2, 0.0
    return speed * dt + 0.5 * accel * dt ** 2, speed + accel * dt


def arc(yaw: float, distance: float, curvature: float) -> tuple[float, float, float]:
    """Displacement and heading change along an arc (chord form, exact through zero curvature)."""
    dyaw = curvature * distance
    half = 0.5 * dyaw
    chord = distance * np.sinc(half / np.pi)       # np.sinc(x) = sin(pi x) / (pi x)
    return chord * np.cos(yaw + half), chord * np.sin(yaw + half), dyaw
