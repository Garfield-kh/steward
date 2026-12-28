"""Exercise the depth inversion without robot assets, a simulator or an episode download."""
from unittest.mock import patch

import numpy as np
import pytest

import wrist_gap


def fixture():
    # An analytic rectangular plate on each side at constant optical depth.
    corners = np.array([[3, 0, 60.], [14, 0, 60.], [14, 42, 60.], [3, 42, 60.]])
    mesh = corners[[[0, 1, 2], [2, 3, 0]]]
    k = np.array([[397.041279, 0, 320], [0, 397.041279, 240], [0, 0, 1.]])
    h5 = {"additional_info/frequency": np.array(25)}
    travel = np.array([[[0., 0.], [1.74, 21.12]], [[44., 33.46], [.25, 0.86]]])
    x = np.arange(640)+.5-320
    y = np.arange(480)+.5-240
    for i, hand in enumerate(("left", "right")):
        depth = np.full((2, 480, 640), 250, np.uint16)
        for q, image in zip(travel[:, i], depth, strict=True):
            for displacement, sign in zip(q, (-1, 1), strict=True):
                offset = sign*x*60/k[0, 0]-displacement
                image[np.ix_((y >= 0) & (y*60/k[1, 1] <= 42), (offset >= 3) & (offset <= 14))] = 60
        depth[:, 335:410] = 25
        key = f"vision/cam_{hand}_wrist/"
        h5[key+"intrinsic_matrix"] = k
        h5[key+"approximate_depths"] = depth
    return h5, travel, ([mesh, mesh], .8, 50.)


def test_two_asymmetric_jaws_survive_partial_occlusion_and_only_simulated_contacts_are_labeled():
    h5, travel, geometry = fixture()
    joints = np.zeros((2, 16))
    joints[:, [6, 7, 14, 15]] = travel.reshape(2, 4)/1000
    joints[0, 6] += .006
    with patch.object(wrist_gap, "geometry", return_value=geometry):
        result, rows = wrist_gap.measure(h5, None, dict(joints=joints, counts=np.eye(2)))
    for row, q in zip(rows, travel.reshape(4, 2), strict=True):
        np.testing.assert_allclose([row["q7_mm"], row["q8_mm"]], q, atol=.08)
        assert abs(row["gap_mm"]-.8-sum(q)) <= row["sensitivity_mm"]
    assert result["min_support_rows"] == len(wrist_gap.ROWS)-75
    assert result["near_closed"]["hand_frames"] == 1
    assert result["near_closed"]["mae_mm"] == pytest.approx(6., abs=.16)
    assert result["attached"]["hand_frames"] == result["unattached"]["hand_frames"] == 2
    assert result["all"]["beyond_sensitivity"] == 1


def test_frozen_links_use_the_rotated_flange_axis_and_ignore_auxiliary_joint_arrays():
    h5, travel, geometry = fixture()
    names = [s+f"_link{i}" for s in "RL" for i in (8, 6, 7)]
    frames = np.tile(np.eye(4), (2, len(names), 1, 1))
    frames[..., :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    for i, side in enumerate("LR"):
        frames[:, names.index(side+"_link7"), 0, 3] = -(.025+travel[:, i, 0]/1000)
        frames[:, names.index(side+"_link8"), 0, 3] = .025+travel[:, i, 1]/1000
    with patch.object(wrist_gap, "geometry", return_value=geometry):
        result, rows = wrist_gap.measure(h5, None, dict(names=names, frames=frames, joints=np.ones((2, 16))))
    assert result["source"] == "link_transforms" and result["all"]["max_mm"] < .16
    assert result["attached"] is None and result["unattached"] is None
    assert all(r["attached"] is None for r in rows)


def test_missing_or_inconsistent_depth_cannot_be_filled_from_the_replay():
    h5, _, geometry = fixture()
    replay = dict(joints=np.zeros((2, 16)), counts=np.zeros((2, 2)))
    h5["vision/cam_right_wrist/approximate_depths"][1] = 0
    with patch.object(wrist_gap, "geometry", return_value=geometry):
        with pytest.raises(ValueError, match="right wrist.*frames.*1"):
            wrist_gap.measure(h5, None, replay)
        h5["vision/cam_left_wrist/intrinsic_matrix"][0, 0] *= .5
        with pytest.raises(ValueError, match="intrinsics"):
            wrist_gap.measure(h5, None, replay)


def test_section_interpolates_both_scanline_and_depth_cut():
    triangle = np.array([[[1., -1., 40.], [5., 1., 40.], [4., 0., 80.]]])
    points = wrist_gap.section(triangle, 0, 60)
    np.testing.assert_allclose(points[np.argsort(points[:, 1])], [[3., 40.], [3.5, 60.]])
