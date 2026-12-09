"""Every parameter file loads, has a source, and holds plausible values."""
import pathlib

import pytest

from common.params import load_params, load_source
from common.paths import PARAMS_DIR

PARTS = sorted(p.stem for p in pathlib.Path(PARAMS_DIR).glob("*.yaml"))


@pytest.mark.parametrize("part", PARTS)
def test_parameter_file_loads(part):
    assert load_params(part)
    assert load_source(part)


def test_missing_file_names_the_part():
    with pytest.raises(FileNotFoundError, match="no parameter file for 'missing'"):
        load_params("missing")


# physically plausible ranges per value
RANGES = {
    "vehicle": {"length_m": (3, 6), "width_m": (1.5, 2.5), "wheelbase_m": (2, 4),
                "no_slip_behind_gps_m": (0, 2), "max_steer_deg": (10, 45)},
    "perception": {"delay_s": (0.0, 1.0)},
    "following": {"min_gap_m": (0.5, 5), "decel_mps2": (0.05, 3)},
    "outer_area": {"beside_m": (0, 3), "behind_m": (0, 6), "decel_mps2": (0.2, 3),
                   "onset_jerk_mps3": (0.1, 10), "release_jerk_mps3": (0.1, 10)},
    "junction_check": {"up_m": (2, 40), "down_m": (0, 20), "commit_m": (0, 15),
                       "delay_s": (0, 3), "wait_s": (0, 10), "stop_gap_m": (0, 5)},
    "safety_corridor": {"beside_m": (0, 1.5), "decel_mps2": (2, 10), "jerk_mps3": (2, 30)},
    "speed_profile": {"cruise_kmh": (5, 30), "plateau_kmh": (2, 20), "launch_mps2": (0.1, 2),
                      "brake_mps2": (0.1, 2), "stop_decel_mps2": (0.1, 2)},
    "mpc": {"max_accel_mps2": (0.1, 3), "min_accel_mps2": (-10, -1), "max_steer_rate_dps": (1, 90)},
}


@pytest.mark.parametrize("part", sorted(RANGES))
def test_values_are_physically_plausible(part):
    values = load_params(part)
    for key, (lo, hi) in RANGES[part].items():
        assert lo <= values[key] <= hi, f"{part}.{key} = {values[key]}"
