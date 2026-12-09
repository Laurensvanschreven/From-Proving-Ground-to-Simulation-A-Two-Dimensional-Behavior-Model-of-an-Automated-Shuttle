"""The speed profile fit (fitting/speed_profile): turn detection on a recorded drive, yield
detection, the event fit, and the fit on the calibration drives."""
import math

import numpy as np
import pytest

from fitting.speed_profile.fit import Drive, reacting, turns
from common.geometry import arclength
from common.scenario import Track


def corner_drive(radius: float = 12.0) -> Drive:
    """Southbound past the anchor, a 90° left turn of `radius` 20 m after it, then east."""
    before = np.column_stack([np.full(400, 763.06), np.linspace(1740.0, 1680.0, 400)])
    angle = np.linspace(0.0, math.pi / 2, 200)
    arc = np.column_stack([763.06 + radius * (1 - np.cos(angle)),
                           1680.0 - radius * np.sin(angle)])
    after = np.column_stack([np.linspace(arc[-1, 0], arc[-1, 0] + 60, 300),
                             np.full(300, arc[-1, 1])])
    xy = np.vstack([before, arc[1:], after[1:]])
    s = arclength(xy)
    yaw = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
    track = Track(s / 3.0, xy[:, 0], xy[:, 1], yaw, np.full(len(s), 3.0))
    return Drive("test/corner", track, s, None)


def test_the_turn_is_found_from_where_the_road_starts_to_curve():
    d = corner_drive()
    (a, b), = turns(d)
    arc_start, arc_end = 60.0, 60.0 + 12.0 * math.pi / 2
    assert d.s[a] == pytest.approx(arc_start, abs=2.0)
    assert d.s[b] == pytest.approx(arc_end, abs=2.0)


def test_a_hard_braking_and_its_recovery_are_marked_but_normal_braking_is_not():
    t = np.arange(0.0, 40.0, 0.05)
    v = np.minimum(0.47 * t, 5.0)                               # launch to cruise
    v = np.where(t > 15, np.maximum(5.0 - 0.3 * (t - 15), 2.25), v)   # normal braking to a plateau
    dip = (t > 25) & (t < 31)                                   # brakes at 2 m/s², then back up
    v = np.where(dip, np.maximum(2.25 - 2.0 * (t - 25), np.minimum(0.0 + 0.5 * (t - 26.1), 2.25)),
                 v)
    track = Track(t, np.cumsum(v) * 0.05, np.zeros(len(t)), np.zeros(len(t)), v)
    marked = reacting(track)
    assert not marked[t < 24.9].any() and not marked[t > 31.0].any()
    assert marked[(t > 25.2) & (t < 30.0)].all()


def test_an_event_is_fitted_with_its_rate_and_edge_jerks_and_labelled():
    """A braking from cruise into a plateau at 0.35 m/s², its onset at 0.3 m/s³ and its end at
    0.15 m/s³: the ramp model recovers all three, and the braking is labeled as into a turn."""
    from fitting.speed_profile.fit import event_groups, events
    dt, t, a = 0.05, [0.0], [0.0]
    for duration, jerk in ((10.0, 0.0), (0.35 / 0.3, -0.3), (8.0, 0.0), (0.35 / 0.15, 0.15),
                           (10.0, 0.0)):
        for _ in range(int(round(duration / dt))):
            t.append(t[-1] + dt)
            a.append(a[-1] + jerk * dt)
    t, a = np.array(t), np.array(a)
    v = 5.4 + np.cumsum(a) * dt
    track = Track(t, np.cumsum(v) * dt, np.zeros(len(t)), np.zeros(len(t)), v, a)
    groups = event_groups(events([Drive("test/braking", track, np.cumsum(v) * dt, None)]))
    (rate, event), = groups["brake_mps2"]
    assert rate == pytest.approx(0.35, rel=0.03)
    assert groups["falls"][0][0] == pytest.approx(0.3, rel=0.15)        # its onset
    assert groups["braking_ends"][0][0] == pytest.approx(0.15, rel=0.15)
    assert event["before"] == "constant" and event["after"] == "constant"


def test_a_launch_with_a_pause_is_not_steady():
    from fitting.speed_profile.fit import steady
    t = np.arange(0.0, 12.0, 0.05)
    v = 0.47 * t
    assert steady(t, v, np.full(len(t), 0.47))
    paused = np.where((t > 4) & (t < 5), 0.0, 0.47)              # a 1 s pause on the way up
    assert not steady(t, np.cumsum(paused) * 0.05, paused)
