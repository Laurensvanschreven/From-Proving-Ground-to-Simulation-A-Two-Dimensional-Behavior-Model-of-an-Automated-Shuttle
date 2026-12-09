"""The path progress moves forward, stays put when standing still, and never jumps."""
import math

import numpy as np

from shuttle_sim.planning.path.synthetic import path_from_pieces
from shuttle_sim.config import PathConfig
from shuttle_sim.messages import Path
from shuttle_sim.planning.path.progress import PathProgress


def test_follows_a_moving_point_and_stays_when_stopped():
    path = path_from_pieces([(50.0, 0.0)])
    progress = PathProgress(path, PathConfig())
    for x in (1.0, 2.0, 3.0):
        progress.update(x, 0.1, max_travel_m=1.2)
    assert math.isclose(progress.s, 3.0)
    progress.update(3.0, 0.1, max_travel_m=0.0)
    assert math.isclose(progress.s, 3.0)


def test_does_not_jump_to_a_part_of_the_route_that_passes_close_by():
    # an out-and-back route: the way back runs 2 m beside the way out
    out_x = np.arange(0.0, 40.0, 0.1)
    x = np.concatenate([out_x, out_x[::-1]])
    y = np.concatenate([np.zeros_like(out_x), np.full_like(out_x, 2.0)])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    path = Path(x=x, y=y, yaw=np.zeros_like(x), s=s, curvature=np.zeros_like(x))
    progress = PathProgress(path, PathConfig())
    progress.update(5.0, 1.5, max_travel_m=1.0)   # closer to the way back, but that is far ahead
    assert progress.s < 10.0
