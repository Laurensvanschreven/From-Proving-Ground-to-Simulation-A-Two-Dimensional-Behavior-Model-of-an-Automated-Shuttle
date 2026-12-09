"""Polylines and arc length (common/geometry.py)."""
import math

import numpy as np
import pytest

from common.geometry import (arclength, chord_curvature, chord_headings, cut, headings, length,
                                  points_at, project, resample, without_repeats)

L_SHAPE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 5.0]])


def circle(radius: float, points: int = 20000) -> np.ndarray:
    angle = np.linspace(0.0, math.pi, points)
    return np.column_stack([radius * np.sin(angle), radius * (1 - np.cos(angle))])


def test_arclength_and_length():
    assert arclength(L_SHAPE) == pytest.approx([0.0, 10.0, 15.0])
    assert length(L_SHAPE) == pytest.approx(15.0)


def test_repeated_points_are_dropped():
    assert len(without_repeats(np.array([[0, 0], [0, 0], [1, 0], [1, 0]], float))) == 2


def test_points_at_distances_along():
    assert points_at(L_SHAPE, 12.0) == pytest.approx([10.0, 2.0])
    assert points_at(L_SHAPE, np.array([0.0, 5.0])) == pytest.approx(np.array([[0.0, 0.0],
                                                                               [5.0, 0.0]]))


def test_resample_is_even_and_keeps_both_ends():
    xy = resample(L_SHAPE, 0.1)
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    assert len(xy) == 151
    assert xy[0] == pytest.approx(L_SHAPE[0]) and xy[-1] == pytest.approx(L_SHAPE[-1])
    assert steps.max() <= 0.1 + 1e-9                # a corner point may be cut, never stretched
    assert arclength(xy)[-1] == pytest.approx(15.0, abs=1e-3)


def test_cut_between_two_distances():
    part = cut(L_SHAPE, 5.0, 12.0)
    assert part[0] == pytest.approx([5.0, 0.0]) and part[-1] == pytest.approx([10.0, 2.0])
    assert length(part) == pytest.approx(7.0)


def test_project_finds_the_perpendicular_foot_within_a_window():
    distance, s, heading = project(L_SHAPE, np.array([4.0, 1.5]))
    assert (distance, s, heading) == pytest.approx((1.5, 4.0, 0.0))
    distance, s, heading = project(L_SHAPE, np.array([4.0, 1.5]), s_from=11.0)
    assert (distance, s, heading) == pytest.approx((6.0, 11.5, math.pi / 2))
    # within a window on a piece whose perpendicular foot lies before it: its edge
    distance, s, _ = project(L_SHAPE, np.array([4.0, 1.5]), s_from=6.0, s_to=8.0)
    assert (distance, s) == pytest.approx((math.hypot(2.0, 1.5), 6.0))


def test_headings_and_curvature_of_a_circle():
    xy = resample(circle(10.0), 0.1)
    assert headings(xy)[len(xy) // 2] == pytest.approx(math.pi / 2, abs=1e-3)
    assert chord_headings(xy, 1.0)[len(xy) // 2] == pytest.approx(math.pi / 2, abs=1e-3)
    assert chord_curvature(xy, 1.0)[50:-50] == pytest.approx(0.1, rel=1e-3)
