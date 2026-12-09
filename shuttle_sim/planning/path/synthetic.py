"""Synthetic paths from straights, arcs and clothoids (length, start and end curvature)."""
import math

import numpy as np

from shuttle_sim.messages import Path

_FINE_M = 0.01


def path_from_pieces(pieces: list[tuple[float, ...]], spacing_m: float = 0.1) -> Path:
    """`pieces`: (length_m, curvature) or (length_m, curvature_start, curvature_end) in driving
    order; curvature > 0 turns left."""
    pieces = [(p[0], p[1], p[1]) if len(p) == 2 else p for p in pieces]
    total = sum(length for length, _, _ in pieces)
    s_fine = np.arange(0.0, total + 1e-9, _FINE_M)
    curvature = np.empty_like(s_fine)
    yaw = np.empty_like(s_fine)

    s_start, yaw_start = 0.0, 0.0
    for length, k0, k1 in pieces:
        d = s_fine - s_start
        in_piece = (d >= -1e-9) & (d <= length + 1e-9)
        dk = (k1 - k0) / length
        curvature[in_piece] = k0 + dk * d[in_piece]
        yaw[in_piece] = yaw_start + k0 * d[in_piece] + 0.5 * dk * d[in_piece] ** 2
        s_start += length
        yaw_start += k0 * length + 0.5 * (k1 - k0) * length

    # position: integrate the heading over each 1 cm step (midpoint heading)
    yaw_mid = 0.5 * (yaw[1:] + yaw[:-1])
    x = np.concatenate([[0.0], np.cumsum(_FINE_M * np.cos(yaw_mid))])
    y = np.concatenate([[0.0], np.cumsum(_FINE_M * np.sin(yaw_mid))])

    s = np.arange(0.0, total + 1e-9, spacing_m)
    pick = np.rint(s / _FINE_M).astype(int)
    return Path(x=x[pick], y=y[pick], yaw=yaw[pick], s=s_fine[pick], curvature=curvature[pick])


def straight() -> Path:
    return path_from_pieces([(60.0, 0.0)])


def turn_90(radius_m: float = 10.0, transition_m: float = 6.0) -> Path:
    k = 1.0 / radius_m
    arc = (0.5 * math.pi - transition_m * k) * radius_m   # heading of both clothoids subtracted
    return path_from_pieces([(20.0, 0.0), (transition_m, 0.0, k), (arc, k),
                             (transition_m, k, 0.0), (25.0, 0.0)])


def s_curve(radius_m: float = 12.0, angle_deg: float = 60.0, transition_m: float = 6.0) -> Path:
    k = 1.0 / radius_m
    arc = (math.radians(angle_deg) - transition_m * k) * radius_m
    return path_from_pieces([(15.0, 0.0), (transition_m, 0.0, k), (arc, k),
                             (2 * transition_m, k, -k), (arc, -k),
                             (transition_m, -k, 0.0), (20.0, 0.0)])


PATHS = {"straight": straight, "turn_90": turn_90, "s_curve": s_curve}
