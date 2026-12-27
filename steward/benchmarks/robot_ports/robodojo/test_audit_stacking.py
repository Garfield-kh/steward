"""Offline X5 intrusion regression, independent of OpenUSD and hardware."""
from io import BytesIO

import numpy as np
import pytest

import audit_stacking as audit


def test_spanning_finger_triangle_at_an_intermediate_sample(monkeypatch):
    # Every corner is outside the cube. The interior cuts across its rotated +Z face.
    tri = np.array([[[-.04, -.04, 0.], [.04, -.04, 0.], [0., .04, 0.]]])
    monkeypatch.setattr(audit, "finger_mesh", lambda assets, i: tri)

    class Rig:
        def fk(self, link, q):
            pose = np.eye(4)
            pose[0, 3] = q["R_joint7"] if link == "R_link7" else .5
            return pose

    blocks = np.tile(np.eye(4), (3, 3, 1, 1))
    blocks[:, :, 0, 3] = -1.
    blocks[:, 1] = [[0., 0., 1., 0.], [0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 0., 1.]]
    tri[:] = tri @ blocks[0, 1, :3, :3].T

    def sample(depth):
        trace = BytesIO()
        q = np.zeros((3, 16))
        q[:, 14] = [.03, .0175-depth/1000, .03]
        np.savez(trace, joints=q, controls=np.zeros((2, 14)), blocks=blocks)
        trace.seek(0)
        return audit.check_npu_stack(trace, None, Rig())

    assert sample(0.) == 0.
    assert sample(.14) == pytest.approx(.14)
    with pytest.raises(AssertionError, match="0.160000 mm"):
        sample(.16)
