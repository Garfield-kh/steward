"""Opt-in, STEWARD_HELD_TOOL_BOX_FIX=1: a held tool's box is sized
along its own heading (the frame its Box2D footprint is read in), not along the world axes."""

from __future__ import annotations

import math

import numpy as np
import pytest


def _held_driver(monkeypatch, flag: bool, yaw: float):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track
    from steward.math3d import yaw_from_quat

    if flag:
        monkeypatch.setenv("STEWARD_HELD_TOOL_BOX_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_HELD_TOOL_BOX_FIX", raising=False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    grip = est.gripper_position()
    est.tracks["e:1"] = Track(id="e:1", category_counts={"electric_screwdriver": 5.0}, pos=np.array(grip, float),
                              var=np.full(3, 1e-6), yaw=yaw, yaw_var=1e-4,
                              size=np.array([0.16, 0.035, 0.039], float), observations=5, first_seen=0.0,
                              last_seen=0.0, existence=1.0)
    body = {"odometry": dict(est.odometry), "joints": dict(est.joints)}
    est.mark_held("e:1", since=est.stamp, body=body)
    es = est.to_scene({"odometry": body["odometry"], "joints": body["joints"], "stamp": est.stamp})
    ent = es.find("e:1")
    size = ent.rigid.links[0].geometry["collision"][0]["size"]
    return size, yaw_from_quat(ent.pose.value["q"]), "toolFeature" in ent.state_vars


def _long_world_heading(size, yaw):
    """World heading of the long side of a Box2D (yaw, sx, sy), modulo pi."""
    h = yaw if size[0] >= size[1] else yaw + math.pi / 2
    return math.atan2(math.sin(2 * h), math.cos(2 * h)) / 2


@pytest.mark.parametrize("yaw", [math.pi / 2, -math.pi / 2, math.pi / 4])
def test_held_driver_box_keeps_its_shaft_along_its_heading_with_the_flag(monkeypatch, yaw):
    size, heading, has_feature = _held_driver(monkeypatch, True, yaw)
    assert has_feature
    assert size[0] > 0.15 and size[1] < 0.1, size
    shaft = _long_world_heading(size, heading)
    assert abs(math.sin(shaft - yaw)) < 0.05


def test_without_the_flag_a_driver_held_at_90_deg_is_modelled_across(monkeypatch):
    size, heading, _ = _held_driver(monkeypatch, False, math.pi / 2)
    shaft = _long_world_heading(size, heading)
    assert abs(math.cos(shaft - math.pi / 2)) < 0.05, "world-axis extent read in the turned frame"


def test_a_driver_held_along_world_x_is_unchanged(monkeypatch):
    a, _, _ = _held_driver(monkeypatch, False, 0.0)
    b, _, _ = _held_driver(monkeypatch, True, 0.0)
    assert b == pytest.approx(a, abs=1e-6)
