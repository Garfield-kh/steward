"""Check sparse packing, servo saturation and Ascend contact integration."""
import os
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from npu_constraints import NpuConstraints, _constraints, drive_damping, pack


def test_constraint_rows_keep_coupled_dofs_and_friction_bounds():
    jac = np.array([[1., 0., 0.], [0., 0., -2.]])
    inertia = np.array([[2., .5, 0.], [.5, 1., 0.], [0., 0., .5]])
    packed = _constraints(jac, inertia, [1., 2.], np.array([.5, .25]), np.array([.1, 0.]), 1)
    np.testing.assert_allclose(packed[:12], [2, 1, .5, .4, -.1, .1, 0, 1, 2, 1, 0, .5])
    np.testing.assert_allclose(packed[12:], [1, 2, .25, 1/2.25, 0, np.finfo(np.float32).max, 2, -2, -1])
    with pytest.raises(ValueError, match="diagonal"):
        _constraints(jac, -inertia, [1., 2.], np.zeros(2), np.zeros(2), 0)


def pressing_slide():
    return mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".004" gravity="0 0 0" cone="pyramidal" integrator="implicitfast"/>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .0099"><joint name="drive" type="slide" axis="0 0 1" damping=".5"/>
          <geom type="sphere" size=".01" mass=".1"/>
        </body>
      </worldbody>
      <actuator><position joint="drive" kp="2300" kv="100" forcerange="-100 100"/></actuator>
    </mujoco>""")


@pytest.mark.parametrize("target,damping", [(-.01, 100.5), (-.1, .5)])
def test_contact_rows_include_the_same_drive_damping_as_integration(target, damping):
    m = pressing_slide()
    state = mj.MjData(m)
    state.ctrl[0] = target
    mj.mj_forward(m, state)
    assert state.nefc == 4
    values = pack(m, state)
    effective = 1 / (.1 + m.opt.timestep * damping)
    np.testing.assert_allclose(values[3:5], [effective, effective], rtol=1e-6)
    rows = values[5:].reshape(4, 9)
    jac = state.efc_J.reshape(-1)
    np.testing.assert_allclose(rows[:, 8], jac * effective, rtol=1e-6)
    np.testing.assert_allclose(rows[:, 3], 1 / (jac*jac*effective + state.efc_R), rtol=1e-6)


def slide():
    return mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".004" gravity="0 0 0" cone="pyramidal" integrator="implicitfast"/>
      <worldbody><body><joint name="drive" type="slide" axis="0 0 1" armature=".01" damping=".5"/>
      <geom type="sphere" size=".01" mass=".1"/></body></worldbody>
      <actuator><position joint="drive" kp="2300" kv="100" forcerange="-100 100"/></actuator>
    </mujoco>""")


@pytest.mark.parametrize("force,expected", [(99.99, 100.5), (-100., .5), (100., .5)])
def test_saturated_servo_retains_only_the_joint_damper(force, expected):
    m = slide()
    data = mj.MjData(m)
    data.actuator_force[0] = force
    np.testing.assert_allclose(drive_damping(m, data), [expected])


@pytest.mark.skipif(os.getenv("STEWARD_TEST_ISAAC_NPU") != "1"
                    or not Path(os.getenv("STEWARD_NPU_DYNAMICS", "unused")).with_name("constraints.so").is_file(),
                    reason="Requires the Ascend X5 contact library")
@pytest.mark.parametrize("mode", ["free", "saturated", "resting"])
def test_device_velocity_matches_single_step_reference(mode):
    from npu_tasks import _device

    model = slide()
    if mode == "resting":
        model = mj.MjModel.from_xml_string("""
        <mujoco><option timestep=".004" cone="pyramidal" integrator="implicitfast"/>
          <worldbody><geom type="plane" size="1 1 .1"/>
            <body pos="0 0 .0199"><freejoint/><geom type="sphere" size=".02" mass=".05"/></body>
          </worldbody>
        </mujoco>""")
    solver = NpuConstraints(model, _device(0))
    a, b = mj.MjData(model), mj.MjData(model)
    if mode != "resting":
        a.ctrl[:] = b.ctrl[:] = .1 if mode == "saturated" else .01
    solver.step(a)
    mj.mj_step(model, b)
    assert solver.ticks == 1 and (solver.rows > 0) == (mode == "resting")
    np.testing.assert_allclose(a.qvel, b.qvel, atol=2.e-5, rtol=1.e-5)
    np.testing.assert_allclose(a.qpos, b.qpos, atol=1.e-6)


@pytest.mark.skipif(os.getenv("STEWARD_TEST_ISAAC_NPU") != "1", reason="Requires the Ascend X5 solver")
def test_pressing_drive_integrates_the_acceleration_used_by_the_contact_solve():
    from npu_tasks import _device

    model = pressing_slide()
    solver = NpuConstraints(model, _device(0))
    data = mj.MjData(model)
    data.ctrl[:] = -.01
    solver.step(data)
    assert solver.rows == 4 and data.qfrc_constraint[0] > 0
    np.testing.assert_allclose(data.qvel, model.opt.timestep * data.qacc, atol=2e-6)
    effective = .1 + model.opt.timestep * 100.5
    np.testing.assert_allclose(data.qacc * effective, data.qfrc_actuator + data.qfrc_constraint, atol=2e-5)
