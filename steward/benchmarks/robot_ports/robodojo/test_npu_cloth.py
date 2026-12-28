"""Garment topology, contact and end-to-end Kit-free X5 checks."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from npu_cloth import CAPACITY, SPRINGS, NpuCloth, coefficients, topology


def test_welded_edge_has_two_triangles_and_one_cross_spring():
    # A duplicate vertex on the diagonal marks a texture seam.
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0]])
    x, ids, model = topology(p, np.array([[0, 1, 2], [1, 3, 4]]))
    np.testing.assert_array_equal(x[ids], p)
    assert ids[2] == ids[4] and len(x) == 4
    assert model[:, -1].sum() == pytest.approx(1.)
    assert model[ids[2], -1] == pytest.approx(1./3)
    incidents = model[:, 2+2*SPRINGS:-1]
    assert incidents[:, 0].sum() == 6
    assert set(incidents[ids[0], 1:3]) == {ids[1], ids[2]}
    # Only the diagonal has a second face. Its opposite corner is id 3.
    ring = model[:, 3+4*SPRINGS:-1].reshape(len(x), SPRINGS, 4)
    np.testing.assert_allclose(ring[ids[0], 0], [ids[0], ids[3], ids[2], .5])
    np.testing.assert_allclose(ring[ids[1], :2, 3], [.5, .5])
    assert model[:, 0].sum() == 10
    assert model[:, 1].sum() == 12
    a, b = model[ids[[0, 3]]]
    assert (a[0], a[1], a[6], b[6]) == (2, 3, ids[3], ids[0])
    assert a[7] == pytest.approx(np.sqrt(2))


def test_initially_inverted_seam_limits_inversion_after_unfolding():
    # The faces start folded past a right angle. Their normals point in
    # opposite directions and the projected area has magnitude below half.
    p = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., .25, 1.]])
    _, ids, model = topology(p, np.array([[0, 1, 2], [1, 0, 3]]))
    ring = model[:, 3+4*SPRINGS:-1].reshape(len(model), SPRINGS, 4)
    np.testing.assert_allclose(ring[ids[[0, 1, 2]], 0, 3], .25/np.sqrt(1.0625), rtol=1e-6)
    assert ring[ids[3], 0, 3] == pytest.approx(.25)


@pytest.mark.parametrize("face", [[0, 1, 3], [-1, 1, 2], [0, 1, 1], [1., 0., 2.]])
def test_invalid_topology_never_reaches_the_device(face):
    with pytest.raises(ValueError):
        topology(np.eye(3), np.array([face]))


def test_particle_capacity_is_checked_after_welding():
    points = np.arange((CAPACITY+1)*3).reshape(-1, 3)
    with pytest.raises(ValueError, match="maximum"):
        topology(points, np.array([[0, 1, 2]]))


def test_valence_cannot_overflow_device_rows():
    points = np.arange(32*3).reshape(-1, 3)
    with pytest.raises(ValueError, match="spring count"):
        topology(points, np.array([[0, i, i+1] for i in range(1, 31)]))


def test_repeated_triangles_cannot_overflow_incident_face_slots():
    with pytest.raises(ValueError, match="incident cloth triangles"):
        topology(np.eye(3), np.tile([0, 1, 2], (SPRINGS+1, 1)))


def inputs():
    cloth = dict(self_collision=True, particle_mass=.01, stretch_stiffness=1.e8,
                 bend_stiffness=5000., spring_damping=10.)
    system = dict(global_self_collision_enabled=True, solver_position_iteration_count=32,
                  rest_offset=.004, solid_rest_offset=.0025, max_velocity=5.)
    material = dict(damping=.05, gravity_scale=2., friction=.5, particle_friction_scale=.6)
    physics = dict(garment_config=cloth, particle_system=system, particle_material=material)
    return dict(Garment=dict(Top_Long=[dict(physics=physics)]),
                Table=dict(default_ori=[1., 0., 0., 0.], default_pos=[0., 0., .715], scale=[1., 1., .1]))


def test_spring_damping_scales_with_compliance_and_preserves_bulk_drag():
    layout = inputs()
    physics = layout["Garment"]["Top_Long"][0]["physics"]
    garment = physics["garment_config"]
    params = coefficients(layout)
    assert params[3] == pytest.approx(np.exp(-.002*.05))
    np.testing.assert_allclose(params[23:25], [.00005, 1.])
    garment["spring_damping"] = 0.
    undamped = coefficients(layout)
    np.testing.assert_array_equal(undamped[:23], params[:23])
    np.testing.assert_array_equal(undamped[23:25], [0., 0.])
    garment["spring_damping"] = -1.
    with pytest.raises(ValueError, match="damping"):
        coefficients(layout)


def test_layout_sets_contact_gap_gravity_and_compliance():
    layout = inputs()
    params = coefficients(layout)
    np.testing.assert_allclose(params[[0, 1, 2, 6, 7, 9, 10]], [.002, 19.62, .769, .005, .3, .000025, .5])
    layout["Table"]["default_ori"] = [0, 1, 0, 0]
    with pytest.raises(ValueError, match="horizontal"):
        coefficients(layout)


@pytest.mark.parametrize("rest", [.0024, .0025, .017, .020])
def test_clamped_contact_width_must_fit_the_closing_threshold(rest):
    layout = inputs()
    layout["Garment"]["Top_Long"][0]["physics"]["particle_system"]["rest_offset"] = rest
    with pytest.raises(ValueError, match="rest offset"):
        coefficients(layout, [.0005, .0015, .15, 0., .007, .009, .0015])


def test_flange_pad_boxes_keep_individual_inner_offsets_and_reject_rotated_slides():
    from npu_dynamics import pad_geometry

    params = np.zeros((8, 37))
    params[-2:, 3:12] = np.eye(3).ravel()
    params[-2:, :3] = [[.085, .021, 0.], [.085, -.022, 0.]]
    params[-2:, 24:27] = [[.065, -.019, 0.], [.065, .019, 0.]]
    params[-2:, 27:30] = [.007, .0015, .009]
    params[-2:, 34] = 1
    pads = pad_geometry(params)
    np.testing.assert_allclose(pads, [.0005, .0015, .15, 0., .007, .009, .0015])
    coeff = coefficients(inputs(), pads)
    assert coeff[13] == pytest.approx(.004) and coeff[14] > 0
    assert coeff[22] == pytest.approx(5000.)
    np.testing.assert_allclose(coeff[15:22], pads)
    with pytest.raises(ValueError, match="X5 pad values"):
        coefficients(inputs(), pads[:-1])
    params[-1, 3] = -1
    with pytest.raises(ValueError, match="X5 pads"):
        pad_geometry(params)


def test_x5_rejects_a_half_precision_trace_before_launch():
    from types import SimpleNamespace
    from npu_dynamics import NpuWorld

    torch = pytest.importorskip("torch")
    world = NpuWorld.__new__(NpuWorld)
    world.device = torch.device("cpu")
    world.model = torch.zeros(1408, dtype=torch.float32)
    world.state = torch.zeros(416, dtype=torch.float32)
    world.trace = torch.zeros((4, 2, 16), dtype=torch.float16)
    world.cloth = SimpleNamespace(feedback=torch.zeros(40, 16), params=torch.zeros(25))
    with pytest.raises(RuntimeError, match="float32 dynamics buffers"):
        world.step(np.zeros(16))


def test_partial_interval_cannot_publish_a_cloth_state():
    torch = pytest.importorskip("torch")
    cloth = NpuCloth.__new__(NpuCloth)
    cloth.stride = 32
    cloth.steps = 0
    cloth.feedback = torch.zeros((40, 16))
    cloth.feedback[:, 2] = 20
    cloth.feedback[-1, 2] = 19
    cloth.data = torch.zeros(27*32)
    with pytest.raises(RuntimeError, match="Incomplete"):
        cloth.readback()
    assert cloth.data is None and cloth.feedback is None and cloth.steps == 0


def test_table_compression_requires_both_optional_kernel_symbols():
    from types import SimpleNamespace
    from npu_cloth import _cloth_kernels
    from npu_dynamics import _x5_kernel

    x5 = SimpleNamespace(advance_x5_v4=SimpleNamespace(), advance_x5_fold_v4=SimpleNamespace())
    cloth = SimpleNamespace(advance_cloth_v7=SimpleNamespace())
    assert _x5_kernel(x5, False, False) is x5.advance_x5_v4
    assert _x5_kernel(x5, True, False) is x5.advance_x5_fold_v4
    assert _cloth_kernels(cloth, False) == (cloth.advance_cloth_v7, None)
    with pytest.raises(ValueError, match="garment"):
        _x5_kernel(x5, False, True)
    with pytest.raises(RuntimeError, match="Rebuild"):
        _x5_kernel(x5, True, True)
    with pytest.raises(RuntimeError, match="Rebuild"):
        _cloth_kernels(cloth, True)
    x5.advance_x5_fold_table_v1 = SimpleNamespace()
    cloth.advance_cloth_table_v1 = SimpleNamespace()
    assert _x5_kernel(x5, True, True) is x5.advance_x5_fold_table_v1
    standard, table = _cloth_kernels(cloth, True)
    assert standard is cloth.advance_cloth_v7 and table is cloth.advance_cloth_table_v1
    assert len(table.argtypes) == len(standard.argtypes) == 10
    assert len(x5.advance_x5_fold_table_v1.argtypes) == len(x5.advance_x5_fold_v4.argtypes) == 8


def test_settle_and_free_motion_do_not_request_coupled_table_heights(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    torch = pytest.importorskip("torch")
    stream = SimpleNamespace(npu_stream=0)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    cloth = NpuCloth.__new__(NpuCloth)
    cloth.n, cloth.device, cloth.compress_table = 3, torch.device("cpu"), True
    cloth.data = cloth.params = cloth.model = cloth.scratch = cloth.feedback = torch.zeros(1)
    cloth.kernel, cloth.table_kernel = Mock(return_value=0), Mock(return_value=0)
    cloth.readback = Mock()
    cloth.settle()
    cloth.advance(torch.zeros(21, 2, 16))
    assert cloth.kernel.call_count == 21
    assert all(call.args[-2] == 20 for call in cloth.kernel.call_args_list)
    cloth.table_kernel.assert_not_called()
    cloth.substep(torch.zeros(3, 2, 16))
    assert cloth.table_kernel.call_count == 1 and cloth.table_kernel.call_args.args[-2] == 2


device = pytest.mark.skipif(os.getenv("STEWARD_TEST_ISAAC_NPU") != "1", reason="requires one Ascend 910B")


@device
def test_only_coupled_ticks_apply_reversible_table_strain():
    from types import SimpleNamespace
    import torch
    import torch_npu

    torch.npu.set_device(0)
    layout = inputs()
    layout["Garment"]["Top_Long"][0]["physics"]["particle_material"]["gravity_scale"] = 0.
    patch = SimpleNamespace(vertices=np.array([[-.004, .025, .769], [.004, .025, .769], [0., .031, .769]]),
                            faces=np.array([[0, 1, 2]]))
    pads = [.001, .001, .15, 0., .0075, .006, .004]
    cloth = NpuCloth(patch, layout, torch.device("npu:0"), pads=pads, compress_table=True)
    try:
        pose = np.zeros((21, 2, 16), np.float32)
        pose[:, 1, 2] = .95
        pose[:, 1, 3:12] = [0, 0, -1, 0, 1, 0, 1, 0, 0]
        pose[:, 1, 12:15] = .020
        pose[:, 1, 15] = 1.
        motion = torch.from_numpy(pose).to(cloth.device)
        args = (cloth.data, cloth.params, cloth.model, cloth.scratch, motion, cloth.feedback)
        stream = torch.npu.current_stream(cloth.device)
        assert cloth.table_kernel(stream.npu_stream, *(a.data_ptr() for a in args), cloth.n, 20, 16) == -1
        # A full control interval has no corresponding X5 height samples.
        cloth.feedback[0, 10:15:2] = torch.tensor([.001, .002, .004], device=cloth.device)
        cloth.advance(motion)
        np.testing.assert_allclose(cloth.vertices[:, 2], .769, atol=1.e-5)
        assert cloth.evidence()["compress_table"]
        # A 4 mm reduction in layer thickness lowers its middle by 2 mm.
        cloth.substep(motion[:3])
        raw = cloth.data.cpu().numpy()
        np.testing.assert_allclose(raw[2:3*cloth.n:3], .767, atol=1.e-5)
        cloth.feedback[0, 9:15] = 0.
        cloth.substep(motion[:3])
        raw = cloth.data.cpu().numpy()
        np.testing.assert_allclose(raw[2:3*cloth.n:3], .769, atol=1.e-5)
        np.testing.assert_allclose(raw[3*cloth.stride:3*(cloth.stride+cloth.n)], 0., atol=1.e-4)
    finally:
        cloth.close()


@device
def test_free_fall_uses_gravity_and_a_missed_grasp_stays_empty():
    from types import SimpleNamespace
    import torch
    import torch_npu

    torch.npu.set_device(0)
    initial = np.array([[0., 0., 1.], [.01, 0., 1.], [0., .01, 1.]], np.float32)
    mesh = SimpleNamespace(vertices=initial, faces=np.array([[0, 1, 2]]))
    cloth = NpuCloth(mesh, inputs(), torch.device("npu:0"))
    try:
        pose = torch.zeros((21, 2, 16), device=cloth.device, dtype=torch.float32)
        pose[:, :, 3:12] = torch.eye(3, device=cloth.device, dtype=torch.float32).reshape(9)
        pose[0, :, 12:15] = .044
        pose[:, :, 15] = 1
        cloth.advance(pose)
        assert cloth.attachments() == []
        v, z = 0., 1.
        for _ in range(20):
            v -= 19.62*.002
            z += v*.002
            v *= np.exp(-.002*.05)
        np.testing.assert_allclose(cloth.vertices[:, 2], z, atol=1.e-5)
        cloth.settle()
        np.testing.assert_allclose(cloth.vertices[:, 2], .769, atol=1.e-5)
        with pytest.raises(ValueError, match="control interval"):
            cloth.advance(pose[:-1])
    finally:
        cloth.close()


@device
def test_asymmetric_pad_travel_keeps_the_contact_centered():
    from types import SimpleNamespace
    import torch
    import torch_npu

    torch.npu.set_device(0)
    # At capture the inner walls are -14 mm and +24 mm from the flange.
    initial = np.array([[.145, .005, 1.], [.155, .005, 1.], [.15, .005, 1.01]], np.float32)
    mesh = SimpleNamespace(vertices=initial, faces=np.array([[0, 1, 2]]))
    pads = [.001, .001, .15, .005, .008, .01, .0015]
    layout = inputs()
    layout["Garment"]["Top_Long"][0]["physics"]["particle_material"]["gravity_scale"] = 0.
    cloth = NpuCloth(mesh, layout, torch.device("npu:0"), pads=pads)
    try:
        pose = torch.zeros((21, 2, 16), device=cloth.device, dtype=torch.float32)
        pose[:, 0, 2] = 1.
        pose[:, 0, 3:12] = torch.eye(3, device=cloth.device, dtype=torch.float32).reshape(9)
        pose[:, 0, 12:15] = .016
        pose[0, 0, 12:15] = torch.tensor([.018, .023, .013], device=cloth.device)
        pose[:, 0, 15] = 1
        cloth.advance(pose)
        assert cloth.counts == [3, 0]
        offsets = cloth.data[12*cloth.stride:16*cloth.stride].reshape(-1, 4)[:3, 1]
        np.testing.assert_allclose(offsets.cpu().numpy(), 0., atol=1.e-6)
        np.testing.assert_allclose(cloth.vertices[:, 1], 0., atol=1.e-5)
    finally:
        cloth.close()


@device
def test_fold_scene_updates_usd_sensor_and_device_record(tmp_path):
    from isaac_npu import IsaacNpu
    from port import Rig, Port, layout_file

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    profile = Rig("robodojo-arx-x5").profile
    path = layout_file(assets, "fold_clothes", 0, 0)
    app = IsaacNpu(profile, assets, "fold_clothes", path)
    try:
        port = Port(app, profile, tmp_path, "fold_clothes", 0, 0)
        stage = app.application.context.get_stage()
        assert not stage.GetPrimAtPath("/World/block_0")
        points = stage.GetPrimAtPath("/World/target/mesh").GetAttribute("points")
        before = np.asarray(points.Get()).copy()
        np.testing.assert_array_equal(before, app.engine.vertices)
        assert not app.contacts() and not app.done and app.limit == 500
        assert app.evidence()["cloth"]["microsteps"] == 400
        assert not app.evidence()["cloth"]["compress_table"]
        port.command({"joints": {"L_joint1": -.02}})
        assert not np.array_equal(before, app.engine.vertices)
        np.testing.assert_array_equal(points.Get(), app.engine.vertices)
        for rgb, mm in port.capture().values():
            assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8 and np.ptp(rgb) > 0
            assert mm.shape == (480, 640) and mm.dtype == np.uint16 and mm.max() > 0
        record = json.loads((tmp_path / "eval.json").read_bytes())
        assert not record["official"] and not record["success"] and not record["leaderboard_eligible"]
        evidence = record["evidence"]
        assert evidence == app.evidence()
        assert evidence["physics_device"] == evidence["render_device"] == evidence["cloth"]["device"] == "npu:0"
        assert evidence["physics_steps"] == 10 and evidence["cloth"]["microsteps"] == 420
        assert evidence["render_frames"] == 3 and evidence["view"]["garment_updates"] == 2
    finally:
        app.close()
    assert not app.application.is_running()


@device
@pytest.mark.parametrize("compress_table", [False, True])
def test_cloth_between_the_left_pads_resists_closure_then_releases(compress_table):
    from types import SimpleNamespace
    from npu_dynamics import NpuWorld
    from physx_stack import load_arms
    from port import Rig

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    world = NpuWorld(garment=True, compress_table=compress_table)
    cloth = None
    try:
        world.box("table", [0., 0., .715, 1., 0., 0., 0.], [.5, .5, .05], [0.]*3, 0.)
        load_arms(world, Rig("robodojo-arx-x5").profile, assets)
        t = world.frames()["L_link6"]
        local = np.array([[.145, 0., -.005], [.155, 0., -.005], [.15, 0., .005]])
        patch = SimpleNamespace(vertices=local @ t[:3, :3].T + t[:3, 3], faces=np.array([[0, 1, 2]]))
        layout = inputs()
        layout["Garment"]["Top_Long"][0]["physics"]["particle_material"]["gravity_scale"] = 0.
        cloth = NpuCloth(patch, layout, world.device, pads=world.pads, compress_table=compress_table)
        world.cloth = cloth
        target = np.zeros(16)
        target[[6, 7, 14, 15]] = .002
        for _ in range(15):
            world.step(target)
        assert cloth.counts == [3, 0]
        q = world.positions()
        offset = sum(world.pads[:2])
        assert sum(q[14:])+offset < sum(q[6:8])+offset < .008
        target[[6, 7, 14, 15]] = -.01
        for _ in range(15):
            world.step(target)
        assert cloth.counts == [3, 0]
        q = world.positions()
        # With no table support, the compressed patch yields to the closed stop.
        gap = sum(q[6:8])+sum(world.pads[:2])
        assert gap == pytest.approx(offset, abs=1.e-5)
        assert sum(q[14:]) < 1.e-5
        # The drive opens beyond one unloaded layer while remaining below
        # the original capture width. A squeezed patch must detach here.
        target[6:8] = .011
        for _ in range(8):
            world.step(target)
        assert .008 < sum(world.positions()[6:8])+offset < .034
        assert cloth.counts == [0, 0]
        target[6:8] = .044
        for _ in range(8):
            world.step(target)
        assert cloth.counts == [0, 0] and sum(world.positions()[6:8]) > .034
    finally:
        if cloth is not None:
            cloth.close()
        world.close()


def _pad_projection(points, faces, center, half, rotation, *, inside_box=True, with_velocity=False, hulls=None):
    from types import SimpleNamespace
    from check_fold_contact import triangle_depth
    import torch
    import torch_npu

    torch.npu.set_device(0)
    origin = np.array([0., 0., 1.])
    world = origin + (points + center - origin) @ rotation.T
    assert ((triangle_depth(points[faces], half) > 0) == inside_box).all()
    mesh = SimpleNamespace(vertices=world.astype(np.float32), faces=faces)
    layout = inputs()
    layout["Garment"]["Top_Long"][0]["physics"]["particle_material"]["gravity_scale"] = 0.
    pads = [.001, .001, .15, 0., half[0], half[2], half[1]]
    cloth = NpuCloth(mesh, layout, torch.device("npu:0"), pads=pads, hulls=hulls)
    try:
        # Activate the pad only at the last sample to isolate the face projection.
        pose = torch.zeros((21, 2, 16), device=cloth.device, dtype=torch.float32)
        pose[:, 0, 2] = 1.
        pose[:, 0, 3:12] = torch.as_tensor(rotation.T.copy(), device=cloth.device).reshape(9)
        pose[:, 0, 12:15] = .020
        pose[-1, 0, 15] = 1.
        cloth.advance(pose)
        result = (cloth.vertices - origin) @ rotation + origin - center
        if with_velocity:
            velocity = cloth.data[3*cloth.stride:3*(cloth.stride+cloth.n)].cpu().numpy().reshape(-1, 3)
            return result, velocity[cloth.mapping] @ rotation
        return result
    finally:
        cloth.close()


@device
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fan,rotated", [(False, False), (True, False), (False, True)])
def test_two_faces_at_a_pad_corner_clear_both_planes(reverse, fan, rotated):
    from check_fold_contact import triangle_depth

    # The common edge enters the positive X and Y faces by 0.5 and 0.3 mm.
    # The two triangles have different separating axes at the same pad.
    half = np.array([.0075, .0015, .009])
    center = np.array([.15, .0225, 1.])
    points = np.array([[.007, .0012, -.004], [.007, .0012, .004],
                       [0., .0012, 0.], [.007, -.006, 0.]])
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    if fan:
        # A second triangle on the deeper X plane also meets vertex zero.
        points = np.vstack((points, [.007, -.006, -.008]))
        faces = np.vstack((faces, [3, 0, 4]))
    if reverse:
        faces = faces[::-1].copy()
    rotation = np.eye(3, dtype=np.float32)
    if rotated:
        # A measured X5 rotation. The two pad axes are perpendicular to FP32 precision.
        rotation = np.array([[-.49243909, -.59658223, -.63371378],
                             [.55330676, -.77662802, .30116534],
                             [-.67182970, -.20233247, .71253508]], dtype=np.float32)
        assert rotation[:, 0] @ rotation[:, 1] < 0
    result = _pad_projection(points, faces, center, half, rotation)
    np.testing.assert_array_equal(triangle_depth(result[faces], half), np.zeros(len(faces)))
    assert (result[:2, :2] >= half[:2]).all()
    np.testing.assert_allclose(result[:, 2], points[:, 2], atol=1.e-6)
    assert np.max(np.linalg.norm(result-points, axis=1)) < .00061


@device
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("winding", [1, -1])
def test_overhanging_corner_clears_without_shifting_the_edge_between_the_jaws(side, winding):
    from check_fold_contact import triangle_depth

    half = np.array([.0075, .0015, .0092])
    center = np.array([.15, side*.0225, 1.])
    points = np.array([[4.8, 1.73, -8.7], [11.5, -.06, -10.1], [11.5, 1.53, -6.1]])*.001
    points[:, 1] *= -side
    faces = np.array([[0, 1, 2]])[:, ::winding].copy()
    result = _pad_projection(points, faces, center, half, np.eye(3, dtype=np.float32))
    np.testing.assert_array_equal(triangle_depth(result[faces], half), [0.])
    np.testing.assert_allclose(result[[0, 2]], points[[0, 2]], atol=1.e-6)
    shift = result[1] - points[1]
    assert -side*shift[1] > .001 and np.linalg.norm(shift) < .0013
    # The tip moves perpendicular to the new support plane.
    edges = result[[0, 2]] - result[1]
    np.testing.assert_allclose(edges @ shift, [0., 0.], atol=1.e-8)


@device
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_shared_overhang_slides_clear_of_one_rim_without_moving_the_anchors(side, axis, reverse):
    from check_fold_contact import triangle_depth

    # Points 0–1 form the crossing edge. Point 1 constrains both
    # support lines, including the face with a second overhanging point.
    order = [axis, 1, 2-axis]
    half = np.array([.0075, .0015, .0092])[order]
    center = np.array([.15, -side*.0225, 1.])
    points = np.array([[11.5, .0815, 6.9453], [5.7749, 1.6901, 6.324],
                       [6.9894, 1.6901, 1.6859], [9.0468, 1.6392, 11.5633]])[:, order]*.001
    points[:, 1] *= side
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    if reverse:
        faces = faces[::-1, ::-1].copy()
        points[:, axis] *= -1
    result = _pad_projection(points, faces, center, half, np.eye(3, dtype=np.float32))
    np.testing.assert_array_equal(triangle_depth(result[faces], half), [0., 0.])
    np.testing.assert_allclose(result[1:], points[1:], atol=1.e-6)
    shift = result[0]-points[0]
    assert side*shift[1] > 0 and abs(shift[2-axis]) < 1.e-6
    normal = shift/np.linalg.norm(shift)
    # The rotated line passes through the limiting anchor and lies
    # one 10-micrometre skin outside the pad in the contact plane.
    normal[2-axis] = 0.
    clearance = result @ normal - half @ np.abs(normal)
    np.testing.assert_allclose(clearance[:2], 1.e-5, atol=1.5e-6)
    assert np.all(clearance[2:] > 1.e-5)


@device
@pytest.mark.parametrize("index", [7, 8])
@pytest.mark.parametrize("patch", [
    [[-2.308, -5.536, 9.938], [-7.104, -.216, 13.164], [-5.473, -5.512, 7.062]],
    [[-10.517, 1.658, -10.702], [-9.065, 1.132, -14.466], [-11.500, -1.698, -9.538]],
])
def test_x5_ribs_deflect_crossing_faces_beyond_the_pad_box(index, patch):
    from check_fold_contact import finger_crossings, finger_mesh, pad_boxes

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    center, half = pad_boxes(assets)[index]
    mesh = finger_mesh(assets, index).astype(float)-center
    side = 1 if index == 8 else -1
    points = np.array(patch)*[.001, side*.001, .001]
    faces = np.array([[0, 1, 2]])
    assert finger_crossings(points, faces, np.eye(4), mesh) > 0
    result = _pad_projection(points, faces, np.array([.15, -side*.0225, 1.]), half,
                             np.eye(3, dtype=np.float32), inside_box=False)
    assert finger_crossings(result, faces, np.eye(4), mesh) == 0
    assert np.max(np.linalg.norm(result-points, axis=1)) <= .005


@device
def test_x5_hollow_back_remains_open():
    # A face can pass through the channel between the ribs.
    points = np.array([[-14., -5., -2.], [-10., -5., 0.], [-14., -5., 2.]])*.001
    result = _pad_projection(points, np.array([[0, 1, 2]]), np.array([.15, -.0225, 1.]),
                             np.array([.0075, .0015, .00916396]), np.eye(3, dtype=np.float32),
                             inside_box=False)
    np.testing.assert_allclose(result, points, atol=1.e-6)


@device
@pytest.mark.parametrize("index", [7, 8])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rotated", [False, True])
def test_two_faces_meeting_on_a_rib_clear_both_sides_without_a_tangential_kick(index, reverse, rotated):
    from check_fold_contact import finger_crossings, finger_mesh, pad_boxes

    # Only vertex zero lies behind both support planes. Clearing the
    # deeper plane alone leaves the second triangle inside the bevel.
    points = np.array([[-12., -5.90582, -10.16467], [-8., .19004, -10.41039],
                       [-16., -2.42710, -13.32467], [-8., -6.12286, -4.02468],
                       [-16., -8.74001, -6.93896]])*.001
    faces = np.array([[0, 1, 2], [0, 3, 4]])
    if reverse:
        faces = faces[::-1, ::-1].copy()
    side = 1 if index == 8 else -1
    points[:, 1] *= side
    assets = Path(os.environ["ROBODOJO_ASSETS"])
    center, half = pad_boxes(assets)[index]
    mesh = finger_mesh(assets, index).astype(float)-center
    assert finger_crossings(points, faces, np.eye(4), mesh) > 0
    rotation = np.eye(3, dtype=np.float32)
    if rotated:
        rotation[:2, :2] = [[.6, -.8], [.8, .6]]
    result, velocity = _pad_projection(points, faces, np.array([.15, -side*.0225, 1.]), half,
                                       rotation, inside_box=False, with_velocity=True)
    assert finger_crossings(result, faces, np.eye(4), mesh) == 0
    normals = np.array([[.34228186, 0., -.93959732], [.31092757, -side*.95043361, 0.]])
    clearance = normals @ result[0] - [.006043319, .002331956]
    np.testing.assert_allclose(clearance, 1.e-5, atol=1.e-6)
    np.testing.assert_allclose(result[1:], points[1:], atol=1.e-6)
    tangent = normals[1] - normals[0]*(normals[1] @ normals[0])
    assert abs(velocity[0] @ tangent) < .001



def _slide_over_edge(distance, speed, friction, reverse):
    """Two separated triangles. The vertex hits the long edge between its particle spheres."""
    from types import SimpleNamespace
    import torch
    import torch_npu

    torch.npu.set_device(0)
    initial = np.array([[distance, 0., 0.], [14., 0., 0.], [14., 12., 0.],
                        [0., -4., 0.], [0., 8., 0.], [-12., -4., 0.]], dtype=np.float32)
    initial *= .001
    initial[:, 2] = 1.
    if reverse:
        initial[:, 1] *= -1.
    mesh = SimpleNamespace(vertices=initial, faces=np.array([[0, 1, 2], [3, 4, 5]]))
    layout = inputs()
    material = layout["Garment"]["Top_Long"][0]["physics"]["particle_material"]
    material.update(gravity_scale=0., damping=0., particle_friction_scale=friction)
    cloth = NpuCloth(mesh, layout, torch.device("npu:0"))
    try:
        motion = torch.zeros((3, 2, 16), dtype=torch.float32, device=cloth.device)
        velocity = cloth.data[3*cloth.stride:3*(cloth.stride+cloth.n)].reshape(-1, 3)
        for i in cloth.mapping[:3]:
            velocity[int(i), 1] = speed
        cloth.substep(motion)
        xyz = cloth.data[:3*cloth.n].reshape(-1, 3).cpu().numpy()
        return (xyz[cloth.mapping] - initial)*1000
    finally:
        cloth.close()


@device
@pytest.mark.parametrize("reverse", [False, True])
def test_edge_far_endpoint_receives_reaction_beyond_search_radius(reverse):
    # The near and far endpoints start 5.66 and 8.94 mm from the probe.
    # Both must share the reaction even though the hash radius is 6.75 mm.
    move = _slide_over_edge(4., 0., 0., reverse)
    assert move[0, 0] > 0.1 and move[4, 0] < -0.1
    np.testing.assert_allclose(move.sum(0), 0., atol=.001)


@device
@pytest.mark.parametrize("speed", [-.1, .1])
def test_loaded_edge_resists_sliding_without_changing_total_motion(speed):
    free = _slide_over_edge(4., speed, 0., False)
    loaded = _slide_over_edge(4., speed, .6, False)
    for move in (free, loaded):
        np.testing.assert_allclose(move.sum(0), [0., 12*speed, 0.], atol=.002)
    assert abs(loaded[:3, 1].mean()) < abs(free[:3, 1].mean())-.015


@device
def test_sliding_at_rest_distance_does_not_generate_normal_pressure():
    # Tangential travel of one millimetre per microstep leaves the normal gap unchanged.
    move = _slide_over_edge(4.4, .5, .6, False)
    np.testing.assert_allclose(move[:, 0], 0., atol=.001)
    np.testing.assert_allclose(move[:, 1], [2., 2., 2., 0., 0., 0.], atol=.001)


def _spoke_motion(height, rotate=False, one_face=False):
    from types import SimpleNamespace
    import torch
    import torch_npu

    torch.npu.set_device(0)
    # Vertex 0 approaches edge 1--2. Two triangles share edge 2--3.
    # Their opposite tips 0 and 1 share a bend spring but no structural bond.
    initial = np.array([[4., height, 0.], [0., 0., 0.], [12., 0., 0.], [5., 1., 0.]], np.float32)
    faces = np.array([[1, 2, 3], [0, 3, 2]])
    if one_face:
        initial = initial[:3]
        faces = np.array([[0, 1, 2]])
    if rotate:
        initial[:, :2] = initial[:, [1, 0]] * [1., -1.]
    initial *= .001
    initial[:, 2] = 1.
    mesh = SimpleNamespace(vertices=initial, faces=faces)
    layout = inputs()
    material = layout["Garment"]["Top_Long"][0]["physics"]["particle_material"]
    material.update(gravity_scale=0., damping=0., particle_friction_scale=0.)
    cloth = NpuCloth(mesh, layout, torch.device("npu:0"))
    try:
        motion = torch.zeros((3, 2, 16), dtype=torch.float32, device=cloth.device)
        cloth.substep(motion)
        xyz = cloth.data[:3*cloth.n].reshape(-1, 3).cpu().numpy()
        return (xyz[cloth.mapping] - initial)*1000
    finally:
        cloth.close()


@device
@pytest.mark.parametrize("rotate", [False, True])
def test_spokes_share_reaction_with_the_bonded_far_endpoint(rotate):
    # The tips are 5.66 mm apart, outside particle contact. The 4 mm
    # altitude violates edge clearance, even though vertex 2 is bonded
    # to vertex 0 and lies 8.94 mm away, outside the 6.75 mm search.
    move = _spoke_motion(4., rotate=rotate)
    normal = move[:, 0 if rotate else 1]
    assert normal[0] > .1 and normal[1] < -.1 and normal[2] < -.05
    np.testing.assert_allclose(move.sum(0), 0., atol=.001)


@device
@pytest.mark.parametrize("height,one_face", [(4., True), (4.4, False)])
def test_spokes_leave_a_single_face_and_a_resting_patch_free_of_pressure(height, one_face):
    move = _spoke_motion(height, one_face=one_face)
    np.testing.assert_allclose(move, 0., atol=.001)


@device
@pytest.mark.parametrize("index", [7, 8])
@pytest.mark.parametrize("height, hit", [(8., False), (6.5, True), (-6., False), (-4., True)])
def test_x5_bevel_rejects_empty_corners_and_deflects_real_contact(index, height, hit):
    from check_fold_contact import finger_crossings, finger_mesh, pad_boxes, triangle_depth

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    center, half = pad_boxes(assets)[index]
    mesh = finger_mesh(assets, index).astype(float)-center
    side = 1 if index == 8 else -1
    faces = np.array([[0, 1, 2]])
    # Both patches enter the distal box by 0.5 mm along the closing axis.
    # Translating along local Z alone takes one through the sloped wall.
    points = np.array([[6., 1., height], [9., 1., height], [6., 2.2, height]])*[.001, side*.001, .001]
    np.testing.assert_allclose(triangle_depth(points[faces], half), [.0005], atol=1.e-7)
    assert (finger_crossings(points, faces, np.eye(4), mesh) > 0) == hit
    result = _pad_projection(points, faces, np.array([.15, -side*.0225, 1.]), half,
                             np.eye(3, dtype=np.float32))
    assert finger_crossings(result, faces, np.eye(4), mesh) == 0
    if hit:
        np.testing.assert_array_equal(triangle_depth(result[faces], half), [0.])
        assert np.max(np.linalg.norm(result-points, axis=1)) < .0006
    else:
        np.testing.assert_allclose(result, points, atol=1.e-6)


def test_finger_planes_pack_the_hull_relative_to_each_distal_pad():
    from npu_cloth import finger_planes

    # The long proximal end must not move the origin of the distal box.
    corners = np.array([[x, y, z] for x in (-30., -7., 7.) for y in (-2., 2.) for z in (-9., 9.)])*.001
    offsets = np.array([[.05, -.02, 0.], [.05, .02, 0.]])
    meshes = [origin+corners for origin in offsets]
    packed = finger_planes(meshes)
    assert packed.dtype == np.float32
    for row in packed.reshape(2, 8+96*4):
        assert row[0] == 6
        np.testing.assert_allclose(row[1:4], corners.min(0))
        np.testing.assert_allclose(row[4:7], corners.max(0))
        planes = row[8:8+6*4].reshape(6, 4)
        normals, support = planes[:, :3], planes[:, 3]
        assert set(map(tuple, normals)) == set(map(tuple, np.vstack([np.eye(3), -np.eye(3)])))
        np.testing.assert_allclose(support, (normals @ corners.T).max(1))
        assert np.all(np.diff(support) >= 0)
    np.testing.assert_array_equal(finger_planes(None), [0.])


def test_finger_planes_reject_more_facets_than_the_kernel_can_clip():
    from npu_cloth import finger_planes

    # 60 points on a sphere in general position give 116 triangular facets.
    points = np.random.default_rng(0).normal(size=(60, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    with pytest.raises(ValueError, match="Too many X5 hull planes"):
        finger_planes([points, points])


@device
@pytest.mark.parametrize("index", [7, 8])
def test_x5_hull_separates_a_patch_clear_of_the_pad_box_and_stl(index):
    from scipy.spatial import ConvexHull
    from check_fold_contact import finger_crossings, finger_hull_pairs, finger_mesh, pad_boxes

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    center, half = pad_boxes(assets)[index]
    meshes = [finger_mesh(assets, i).reshape(-1, 3) for i in (7, 8)]
    mesh = meshes[index-7].astype(float)-center
    hull = ConvexHull(mesh)
    side = 1 if index == 8 else -1
    points = np.array([[-4., -5., 9.8], [-3., -5., 10.], [-4., -4.5, 9.5]])*[.001, side*.001, .001]
    faces = np.array([[0, 1, 2]])
    assert finger_crossings(points, faces, np.eye(4), mesh.reshape(-1, 3, 3)) == 0
    assert finger_hull_pairs(points, faces, np.eye(4), hull) == 1
    result = _pad_projection(points, faces, np.array([.15, -side*.0225, 1.]), half,
                             np.eye(3, dtype=np.float32), inside_box=False, hulls=meshes)
    assert finger_hull_pairs(result, faces, np.eye(4), hull) == 0
