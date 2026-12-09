"""The projection matches the one the original simulation used, so maps and recordings agree."""
import pytest

from preprocessing.projection import ORIGIN_LAT_DEG, ORIGIN_LON_DEG, wgs84_to_local


def test_origin_maps_to_zero():
    x, y = wgs84_to_local(ORIGIN_LON_DEG, ORIGIN_LAT_DEG)
    assert (float(x), float(y)) == (0.0, 0.0)


def test_matches_the_original_projection():
    # a lane point of the SmartCity map, projected by the original simulation
    x, y = wgs84_to_local(16.83682646295641, 46.89573212161827)
    assert float(x) == pytest.approx(863.6195053517819, abs=1e-9)
    assert float(y) == pytest.approx(1801.552780801425, abs=1e-9)
