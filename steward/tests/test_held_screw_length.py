"""Opt-in, STEWARD_HELD_SCREW_LENGTH_FIX=1: a held toy screw's box
uses the length it was measured standing before the grasp, not the 22 mm catalogue screw's."""

from __future__ import annotations

import numpy as np
import pytest


def _held_screw_height(monkeypatch, flag: bool, height: float = 0.065) -> float:
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track

    if flag:
        monkeypatch.setenv("STEWARD_HELD_SCREW_LENGTH_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_HELD_SCREW_LENGTH_FIX", raising=False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    grip = est.gripper_position()
    est.tracks["e:1"] = Track(id="e:1", category_counts={"toy_screw": 5.0}, pos=np.array(grip, float),
                              var=np.full(3, 1e-6), yaw=0.0, yaw_var=1e-4,
                              size=np.array([0.05, 0.05, height], float), observations=5, first_seen=0.0,
                              last_seen=0.0, existence=1.0)
    body = {"odometry": dict(est.odometry), "joints": dict(est.joints)}
    est.mark_held("e:1", since=est.stamp, body=body)
    es = est.to_scene({"odometry": body["odometry"], "joints": body["joints"], "stamp": est.stamp})
    return float(es.find("e:1").rigid.links[0].geometry["collision"][0]["size"][2])


def test_held_board_screw_keeps_its_measured_length_with_the_flag(monkeypatch):
    without = _held_screw_height(monkeypatch, False)
    with_flag = _held_screw_height(monkeypatch, True)
    assert without < 0.045, "catalogue 22 mm screw plus its radius"
    assert with_flag == pytest.approx(without - 0.022 + 0.065, abs=1e-6)


def test_a_screw_measured_about_catalogue_length_is_unchanged(monkeypatch):
    assert _held_screw_height(monkeypatch, True, 0.025) == pytest.approx(_held_screw_height(monkeypatch, False, 0.025))
