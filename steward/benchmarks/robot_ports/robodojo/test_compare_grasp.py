"""X5 hand selection, same-index pairing, and unavailable wrist estimates."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

import compare_grasp as check


def fixture(tmp_path, monkeypatch):
    raw = b'{"Table":{"default_pos":[0,0,-0.05],"scale":[1,1,0.1],"default_ori":[1,0,0,0]}}'
    (tmp_path/"layout.json").write_bytes(raw)
    n = 5
    report = dict(transitions=n-1, samples=[0, n-1], layout_sha256=hashlib.sha256(raw).hexdigest(),
                  device=dict(physics_device="npu:0", physics_steps=10*(n-1)))
    h5 = {"additional_info/frequency": np.array(25)}
    for key in check.fold.FIELDS:
        records = np.repeat(np.arange(n)[:, None], 6 if "_arm_" in key else 1, axis=1)
        h5["state/"+key+"s"] = records
        h5["action/"+key+"s"] = np.roll(records, -1, axis=0)
    ref = np.tile(np.eye(4), (n, 2, 1, 1))
    ref[:, :, 0, 3] = np.arange(n)[:, None]*.010
    ref[:, :, 2, 3] = np.array([.004, .008, .009, .010, .012])[:, None]
    for i, side in enumerate(check.camera_check.SIDES):
        h5[f"state/{side}_ee_poses"] = np.column_stack([ref[:, i, :3, 3], np.tile([1,0,0,0], (n, 1))])
        h5[f"vision/cam_{side}_wrist/extrinsic_matrix"] = ref[:, i]
    sim = ref.copy()
    sim[:, :, 2, 3] += .003
    data = dict(names=np.array(["L_link6", "R_link6"]), frames=sim, fps=25,
                counts=np.tile([1,0], (n, 1)), cameras=np.tile(np.eye(4), (n, 3, 1, 1)))
    monkeypatch.setattr(check, "tip_point", lambda assets: np.array([0,0,0,1.]))
    gaps = [dict(gap_mm=q, sim_gap_mm=q) for q in (1., 2., 3., 4., 5.) for _ in range(2)]
    monkeypatch.setattr(check.wrist_gap, "measure", lambda *_: ({}, gaps))
    return h5, tmp_path, None, SimpleNamespace(episode="test", states=n), data, report


def test_near_uses_recorded_height_and_gap_requires_attached_hand(tmp_path, monkeypatch):
    inputs = fixture(tmp_path, monkeypatch)
    details, near, loaded = check.sample(*inputs)
    assert details["near"] == 4 and details["closed"] == 2
    assert check.summary(near)["median_bias_mm"] == pytest.approx(3.)
    np.testing.assert_allclose(loaded, [[1,1], [2,2]])
    assert np.argmin(details["flange_mean_mm_by_lag"]) == np.argmin(details["gap_mae_mm_by_lag"]) == 1
    inputs[0]["action/left_arm_joint_states"][0] = 5.
    with pytest.raises(ValueError, match="aligned"):
        check.sample(*inputs)


def test_unstable_wrist_excludes_only_openings_and_other_errors_propagate(tmp_path, monkeypatch):
    inputs = fixture(tmp_path, monkeypatch)
    message = "right wrist: Unstable finger 7 fit at frames [1]"

    def fail(*args):
        raise ValueError(message)

    monkeypatch.setattr(check.wrist_gap, "measure", fail)
    details, near, closed = check.sample(*inputs)
    assert details["excluded_wrist_recording"] == message
    assert len(near) == 4 and not len(closed)
    message = "Invalid geometry"
    with pytest.raises(ValueError, match=message):
        check.sample(*inputs)
