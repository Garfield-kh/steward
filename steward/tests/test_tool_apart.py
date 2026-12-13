"""Opt-in separation of a hand tool from the small parts beside it."""
import math

import numpy as np

from steward.ego.estimator import _small_observations_apart
from steward.ego.perception import box_corners


def _span(cx, cy, long_, short, yaw_deg, h=0.04):
    return box_corners(np.array([cx, cy, 0.75 + h / 2]), np.array([long_, short, h]), math.radians(yaw_deg))


def test_a_screw_beside_a_diagonal_driver_stays_apart_with_the_flag(monkeypatch):
    driver = _span(0.30, -0.50, 0.16, 0.035, -30)
    # A standing screw 6.5 cm off the driver's axis (1.4 cm clear of it): axis-aligned boxes overlap.
    side = np.array([math.sin(math.radians(30)), math.cos(math.radians(30))])
    sx, sy = np.array([0.30, -0.50]) - 0.065 * side
    screw = _span(sx, sy, 0.05, 0.05, 0, h=0.065)
    monkeypatch.delenv("STEWARD_TOOL_APART_FIX", raising=False)
    assert not _small_observations_apart(driver, screw)
    monkeypatch.setenv("STEWARD_TOOL_APART_FIX", "1")
    assert _small_observations_apart(driver, screw)
    assert _small_observations_apart(screw, driver)


def test_two_views_of_one_driver_and_big_things_keep_the_default_policy(monkeypatch):
    monkeypatch.setenv("STEWARD_TOOL_APART_FIX", "1")
    assert not _small_observations_apart(_span(0.30, -0.50, 0.16, 0.035, -30), _span(0.31, -0.505, 0.12, 0.035, -28))
    plate = _span(0.0, 0.0, 0.29, 0.21, 0, h=0.02)  # the board: longer than a hand tool
    assert not _small_observations_apart(plate, _span(0.30, 0.0, 0.16, 0.035, 0))
    # two small pieces are left to the small-hardware rule (a 4 mm gap is not apart without its flag)
    monkeypatch.delenv("STEWARD_SMALL_PARTS_APART_FIX", raising=False)
    assert not _small_observations_apart(_span(0.32, -0.80, 0.046, 0.046, 0), _span(0.32, -0.75, 0.046, 0.046, 0))
