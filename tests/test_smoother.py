"""The smoother (shuttle_sim/planning/path/smoother.py): tight spots are told apart as corners,
spikes and bends, each fixed only where it is, the rest of the path untouched; then one smoothing
spline over the whole path."""
import math

import numpy as np
import pytest

from common.params import load_params
from shuttle_sim.config import SmoothingConfig
from common.geometry import arclength, resample
from common.geometry import chord_curvature as _chord_curvature
from shuttle_sim.planning.path import smoother
from shuttle_sim.planning.path.path_builder import target_radius_m
from shuttle_sim.planning.path.smoother import bezier_peak_curvature, fillet_legs

TARGET_RADIUS_M = target_radius_m(load_params("vehicle"), SmoothingConfig())
ENTRY_FRACTION = load_params("path")["entry_fraction"]

TOLERANCE = 1.01          # the chord measure of the radius is within 1 %


def chord_curvature(xy):
    return _chord_curvature(xy, 1.0)


def classify(xy):
    return smoother.classify(xy, TARGET_RADIUS_M, ENTRY_FRACTION)


def fix(xy):
    return smoother.fix_tight_spots(xy, TARGET_RADIUS_M, ENTRY_FRACTION)


def final_smooth(xy, max_shift=SmoothingConfig().final_shift_m):
    return smoother.final_smooth(xy, 0.1, max_shift)


def polyline(points) -> np.ndarray:
    return resample(np.array(points, float), 0.1)


def smallest_radius(xy) -> float:
    return 1.0 / float(np.abs(chord_curvature(xy)).max())


def arc(radius: float) -> np.ndarray:
    """A half circle of `radius` between two straights, 20 m each."""
    angle = np.linspace(-math.pi / 2, math.pi / 2, 200)
    return polyline(np.vstack([[(-20, -radius)],
                               np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]),
                               [(-20, radius)]]))


@pytest.mark.parametrize("points, turn", [([(-20, 0), (0, 0), (0, 20)], 90),
                                          ([(-20, 0), (0, 0), (14.1, 14.1)], 45)])
def test_a_polyline_corner_is_a_corner_and_gets_the_target_radius(points, turn):
    xy = polyline(points)
    stretches = classify(xy)
    assert [st.kind for st in stretches] == ["corner"]
    assert math.degrees(stretches[0].turn_rad) == pytest.approx(turn, abs=2)
    fixed, left = fix(xy)
    assert left == []
    assert smallest_radius(fixed) * TOLERANCE >= TARGET_RADIUS_M
    assert fixed[0] == pytest.approx(xy[0]) and fixed[-1] == pytest.approx(xy[-1])


def test_the_fillet_is_split_as_recorded_and_meets_the_target_radius():
    entry, exit_ = fillet_legs(math.pi / 2, TARGET_RADIUS_M, ENTRY_FRACTION)
    assert entry / (entry + exit_) == pytest.approx(ENTRY_FRACTION)
    assert 1 / bezier_peak_curvature(entry, exit_, math.pi / 2) == pytest.approx(TARGET_RADIUS_M,
                                                                                 rel=1e-3)
    # the long entry leg barely steps in curvature where it leaves the straight
    entry_jump, exit_jump = exit_ / (2 * entry ** 2), entry / (2 * exit_ ** 2)
    assert entry_jump < exit_jump < 1 / TARGET_RADIUS_M


def test_a_sideways_gap_is_a_spike_and_is_smoothed_nearby_only():
    xy = polyline([(-20, 0), (0, 0), (0, 0.45), (20, 0.45)])
    assert [st.kind for st in classify(xy)] == ["spike"]
    fixed, left = fix(xy)
    assert left == []
    assert smallest_radius(fixed) * TOLERANCE >= TARGET_RADIUS_M
    far = np.abs(fixed[:, 0]) > 8.0                           # outside the smoothing window
    assert np.abs(fixed[far, 1] - np.where(fixed[far, 0] < 0, 0.0, 0.45)).max() < 1e-6


def test_a_curve_wide_enough_is_left_alone():
    xy = arc(14.0)
    assert classify(xy) == []
    fixed, _ = fix(xy)
    assert np.abs(fixed - xy).max() < 1e-3         # only resampled (points move < 1 mm)


def test_a_tight_turn_round_is_a_bend():
    assert [st.kind for st in classify(arc(4.0))] == ["bend"]


def quarter_circle(radius: float = 10.0) -> np.ndarray:
    angle = np.linspace(0.0, math.pi / 2, 20000)
    return polyline(np.column_stack([radius * np.sin(angle), radius * (1 - np.cos(angle))]))


def test_final_waypoints_are_evenly_spaced_along_the_true_arc_length():
    out, _, curvature = final_smooth(quarter_circle(), max_shift=0.001)
    steps = np.linalg.norm(np.diff(out, axis=0), axis=1)
    assert np.ptp(steps) < 1e-6                              # all steps equal
    assert steps[0] == pytest.approx(0.1, rel=2e-3)
    assert arclength(out)[-1] == pytest.approx(10.0 * math.pi / 2, abs=5e-3)
    middle = slice(len(curvature) // 10, -len(curvature) // 10)
    assert curvature[middle] == pytest.approx(0.1, rel=0.02)


def test_final_smoothing_keeps_a_straight_line_and_the_ends():
    line = polyline([(0, 0), (30, 0)])
    out, _, curvature = final_smooth(line)
    assert np.abs(out[:, 1]).max() < 1e-6 and np.abs(curvature).max() < 1e-6
    assert out[0] == pytest.approx(line[0], abs=1e-3)
    assert out[-1] == pytest.approx(line[-1], abs=1e-3)


def test_final_smoothing_moves_no_point_further_than_allowed_and_removes_ripple():
    s = np.linspace(0.0, 40.0, 401)
    ripple = np.column_stack([s, 0.5 * np.sin(s / 4) + 0.01 * np.sin(s * 8)])
    out, _, curvature = final_smooth(ripple, max_shift=0.05)
    a, b = ripple[:-1], ripple[1:]
    for p in out[::10]:
        t = np.clip(np.einsum("ij,ij->i", p - a, b - a) / np.einsum("ij,ij->i", b - a, b - a), 0, 1)
        assert np.linalg.norm(a + t[:, None] * (b - a) - p, axis=1).min() <= 0.05 + 1e-3
    rate_before = np.abs(np.diff(chord_curvature(ripple)) / 0.1)
    rate_after = np.abs(np.diff(curvature) / 0.1)
    assert np.percentile(rate_after, 99) < 0.5 * np.percentile(rate_before, 99)
