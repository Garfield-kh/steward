"""A held driver's shaft estimate stays centred on its grasp-frame pose."""

from __future__ import annotations

import numpy as np
import pytest


def _held(monkeypatch, flag: bool, shift, length=0.16, category="electric_screwdriver"):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track

    monkeypatch.setenv("STEWARD_HELD_TOOL_BOX_FIX", "1")
    if flag:
        monkeypatch.setenv("STEWARD_HELD_DRIVER_REFIT_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_HELD_DRIVER_REFIT_FIX", raising=False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    grip = np.asarray(est.gripper_position(), float)
    size = np.array([0.16, 0.035, 0.039]) if category == "electric_screwdriver" else np.array([0.016, 0.016, 0.06])
    t = Track(id="e:1", category_counts={category: 5.0}, pos=grip.copy(), var=np.full(3, 1e-6), yaw=0.0,
              yaw_var=1e-4, size=size, observations=5, first_seen=0.0, last_seen=0.0, existence=1.0)
    # The shaft as last measured before the grasp: `shift` off the track's pose, `length` long.
    mid = grip + np.asarray(shift, float)
    axis = np.array([1.0, 0.0, 0.0]) if category == "electric_screwdriver" else np.array([0.0, 0.0, 1.0])
    t.tool_feature = {"tip": (mid + axis * length / 2).tolist(), "head": (mid - axis * length / 2).tolist(),
                      "axis": axis.tolist(), "lengthM": length, "radiusM": 0.02, "stamp": 0.0,
                      "source": "rgbd_endpoint_width", "polarityObserved": True}
    est.tracks["e:1"] = t
    body = {"odometry": dict(est.odometry), "joints": dict(est.joints)}
    est.mark_held("e:1", since=est.stamp, body=body)
    es = est.to_scene({"odometry": body["odometry"], "joints": body["joints"], "stamp": est.stamp})
    ent = es.find("e:1")
    return (ent.rigid.links[0].geometry["collision"][0]["size"], ent.state_vars["toolFeature"].value,
            np.asarray(ent.pose.value["p"], float))


def test_far_shaft_swells_the_box_without_the_flag(monkeypatch):
    size, _, _ = _held(monkeypatch, False, [0.25, 0.5, 0.1])
    assert max(size) > 0.5, size


def test_far_shaft_is_recentred_with_the_flag(monkeypatch):
    size, feat, centre = _held(monkeypatch, True, [0.25, 0.5, 0.1])
    assert max(size) < 0.30 and sorted(size)[1] < 0.10, size
    mid = (np.asarray(feat["tip"]) + np.asarray(feat["head"])) / 2
    assert np.linalg.norm(mid - centre) < 1e-6
    assert feat["source"] == "grasp_relative_recentred_on_held_pose"
    assert abs(feat["lengthM"] - 0.16) < 1e-6


def test_overlong_shaft_is_clipped_with_the_flag(monkeypatch):
    size, feat, _ = _held(monkeypatch, True, [0.0, 0.0, 0.0], length=0.9)
    assert feat["lengthM"] == pytest.approx(1.3 * 0.16)
    assert max(size) < 0.30, size


@pytest.mark.parametrize("shift", [[0.0, 0.0, 0.0], [0.02, -0.02, 0.01]])
def test_a_shaft_on_the_held_pose_is_unchanged(monkeypatch, shift):
    a, fa, _ = _held(monkeypatch, False, shift)
    b, fb, _ = _held(monkeypatch, True, shift)
    assert b == pytest.approx(a, abs=1e-9)
    assert fb["tip"] == pytest.approx(fa["tip"]) and fb["source"] == fa["source"]


def test_a_held_screw_is_left_alone(monkeypatch):
    a, fa, _ = _held(monkeypatch, False, [0.2, 0.0, 0.0], length=0.06, category="toy_screw")
    b, fb, _ = _held(monkeypatch, True, [0.2, 0.0, 0.0], length=0.06, category="toy_screw")
    assert b == pytest.approx(a, abs=1e-9) and fb == fa
