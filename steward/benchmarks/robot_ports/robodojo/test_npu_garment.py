"""CPU checks of the T2 garment inputs without a visible accelerator."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pxr")
pytest.importorskip("cv2")

import npu_garment as garment
from npu_normals import LinkNormals
from npu_surface import (
    GarmentReflection, HandOcclusion, StudioShader, _arm_lobe, _attributes, _dome_filter, _fabric_atlas,
    _fabric_lod, _fabric_mips, _fibre, _METAL_RETURN, _minify_fabric, _sky, _studio_diffuse,
    _table_lobes, _table_masking, _table_transmission,
)
from port import Rig


def cloth():
    # Two triangles split at the UV seam, with separate copies of each seam vertex.
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], np.float32)
    uv = points[:, :2].reshape(2, 3, 2).copy()
    uv[1] += .25
    return garment.GarmentMesh(points, np.arange(6, dtype=np.int32).reshape(2, 3), (1, 1, 1), uv,
                                np.zeros((2, 2, 3), np.uint8), roughness_map=np.ones((2, 2), np.uint8))


def test_layout_material_and_indexed_uvs_follow_the_usd_face_order(tmp_path, monkeypatch):
    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/World/mesh")
    mesh.CreatePointsAttr([(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([2, 0, 1])
    mesh.AddTranslateOp().Set((0., 0., .5))
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
    uv.Set([(0., 0.), (1., 0.), (0., 1.)])
    uv.SetIndices([2, 0, 1])
    monkeypatch.setattr(garment, "stage_for", lambda path: stage)
    Image.new("RGB", (3, 2), (4, 12, 180)).save(tmp_path / "blue.png")
    Image.new("L", (3, 2), 100).save(tmp_path / "rough.png")
    (tmp_path / "blue.usda").write_text("""#usda 1.0
def Shader "surface" {
    uniform token info:id = "UsdPreviewSurface"
    color3f inputs:diffuseColor.connect = </color.outputs:rgb>
    float inputs:roughness.connect = </rough.outputs:r>
}
def Shader "color" {
    asset inputs:file = @./blue.png@
    float2 inputs:st.connect = </uv.outputs:result>
}
def Shader "rough" {
    asset inputs:file = @./rough.png@
    float2 inputs:st.connect = </uv.outputs:result>
}
def Shader "uv" {
    float2 inputs:scale = (2, 4)
    float2 inputs:translation = (0.25, 0)
}
""", encoding="utf8")
    record = dict(category_idx=4, default_pos=[0., 1., 0.], default_ori=[1., 0., 0., 0.],
                  scale=[2., 2., 2.], visual={"visual_usd_path": "$Robodojo_ASSETS/blue.usda"})
    result = garment.load_garment(tmp_path, {"Garment": {"Top_Long": [record]}})
    np.testing.assert_array_equal(result.vertices, [[0., 1., 1.], [2., 1., 1.], [0., 3., 1.]])
    np.testing.assert_array_equal(result.faces, [[2, 0, 1]])
    np.testing.assert_allclose(result.uv, [[[.25, 4.], [.25, 0.], [2.25, 0.]]])
    np.testing.assert_array_equal(result.texture[0, 0], [4, 12, 180])
    np.testing.assert_array_equal(result.roughness_map, np.full((2, 3), 100))


def test_deformation_keeps_uv_seams_and_updates_shared_normals(monkeypatch):
    monkeypatch.setattr("physx_stack.stage_for", lambda path: None)
    mesh = cloth()
    normals = LinkNormals({"target": mesh, "table": mesh}, Path(), "cpu")
    attrs = torch.from_numpy(np.vstack([_attributes(mesh)] * 2))
    shader = SimpleNamespace(attrs=attrs, link_normals=normals)
    old = attrs.clone()
    mesh.vertices[5, 2] = .5
    StudioShader.update_garment(shader, mesh)
    assert torch.equal(attrs[2:], old[2:]) and not torch.equal(attrs[:2], old[:2])
    planes = attrs[:2, 3:9].reshape(2, 2, 3).numpy()
    uv = np.einsum("ijk,ilk->ilj", planes, mesh.vertices[mesh.faces]) + attrs[:2, None, 9:].numpy()
    np.testing.assert_allclose(uv, mesh.uv, atol=1.e-6)
    flat = attrs[:2, :3]
    points = torch.from_numpy(mesh.vertices[[1, 4]])
    smooth = normals.sample(torch.tensor([0, 1], dtype=torch.int32), points, flat)
    torch.testing.assert_close(smooth[0], smooth[1])
    assert not torch.allclose(smooth, flat)
    mesh.vertices[5] = mesh.vertices[4]
    StudioShader.update_garment(shader, mesh)
    assert torch.isfinite(attrs).all() and torch.isfinite(normals.rows).all()


def test_culling_refresh_includes_static_triangles_without_replacing_their_vertices():
    mesh = cloth()
    mesh.vertices[:, 2] += 2
    vertices = torch.zeros(9, 3)
    vertices[6:, 0] = 10.
    scene = dict(V=vertices, Fg=torch.arange(9).reshape(-1, 3), cc=torch.zeros(1, 3), cr=torch.zeros(1))
    garment._replace_vertices(scene, mesh, 4)
    torch.testing.assert_close(vertices[:6], torch.from_numpy(mesh.vertices))
    torch.testing.assert_close(vertices[6:, 0], torch.full((3,), 10.))
    torch.testing.assert_close(scene["cc"][0], torch.tensor([5., .5, 1.]))
    assert scene["cr"][0] == (vertices - scene["cc"]).norm(dim=1).max()


def test_garment_uses_home_order_and_per_capture_optics(monkeypatch):
    # The lightweight T2 layout module supplies the same face chunk size as the renderer.
    t2 = Path(__file__).resolve().parents[3] / "npu/ascendsim/common/npu_ascriptor_t2/src_tree/src"
    monkeypatch.syspath_prepend(str(t2))
    rig = Rig("robodojo-arx-x5")
    mesh = cloth()
    identity = dict(default_pos=[0., 0., 0.], default_ori=[1., 0., 0., 0.], scale=[1., 1., 1.])
    layout = dict(Table=identity, Geometry=dict(camera_stand=[identity]))
    monkeypatch.setattr(garment, "load_garment", lambda assets, layout: mesh)
    monkeypatch.setattr(garment, "stage_for", lambda path: SimpleNamespace(GetDefaultPrim=lambda: None))
    monkeypatch.setattr(garment, "robot", lambda stage: ([], {"camera": mesh, "link7": mesh}))
    monkeypatch.setattr(garment, "add_housings", lambda root, visuals: None)
    monkeypatch.setattr(garment, "stand_path", lambda assets, stand: None)
    monkeypatch.setattr(garment, "stand_meshes", lambda path, scale: {})
    scene = dict(V=torch.zeros(6, 3), Fg=torch.arange(6).reshape(-1, 3), cc=torch.zeros(1, 3), cr=torch.zeros(1))
    backend = SimpleNamespace(renderer=SimpleNamespace(scene=scene), previous=np.eye(4),
                              shader=SimpleNamespace(update_garment=lambda mesh: None,
                                                     fabric_light=SimpleNamespace(update=lambda vertices: None)),
                              render=lambda frames, camera, spec: (camera, spec["K"]),
                              evidence=lambda: {}, close=lambda: setattr(backend, "renderer", None))
    monkeypatch.setattr(garment, "NpuView", lambda *args: backend)
    view = garment.GarmentView(Path(), layout, rig, "cpu")
    home = rig.profile["arms"][0]["home"]
    q = dict(home, L_joint1=home["L_joint1"] + .3)
    initial, lens = view.render("cam_left_wrist")
    view.update(mesh.vertices + .1, dict(reversed(list(q.items()))))
    assert backend.previous is None
    moved, _ = view.render("cam_left_wrist")
    assert not np.allclose(initial, moved)
    view.update(mesh.vertices, list(q.values()))
    np.testing.assert_allclose(view.frames["L_link7"], rig.fk("L_link7", q))
    k = lens.copy()
    k[0, 0] += 5
    override, custom = view.render("cam_left_wrist", K=k, world_from_optical=np.eye(4))
    np.testing.assert_array_equal(override, np.eye(4))
    np.testing.assert_array_equal(custom, k)
    default, original = view.render("cam_left_wrist")
    np.testing.assert_allclose(default, moved)
    np.testing.assert_array_equal(original, lens)
    with pytest.raises(ValueError, match="joint"):
        view.update(mesh.vertices, np.zeros(14))
    with pytest.raises(ValueError, match="joint"):
        view.update(mesh.vertices, {"L_joint1": 0.})
    with pytest.raises(ValueError, match="vertices"):
        view.update(np.full_like(mesh.vertices, np.nan), home)
    with pytest.raises(ValueError, match="pinhole"):
        view.render("cam_head", K=np.eye(4))
    with pytest.raises(ValueError, match="world-from-optical"):
        view.render("cam_head", world_from_optical=np.eye(3))
    assert view.evidence()["garment_updates"] == 2
    view.close()
    with pytest.raises(RuntimeError, match="closed"):
        view.update(mesh.vertices, home)


def test_hand_shadow_follows_the_nearest_palm_and_fingertip_in_world_space():
    # Both hands share one pose. Coincident disks must contribute only once.
    xyz = torch.tensor([[0., 0., 0.], [0., .02, 0.], [0., 1., 0.]])
    points = np.array([[-.005, -.01, -.01], [.005, .01, .01]])
    meshes = {f"{s}_link{i}": SimpleNamespace(vertices=points) for s in "LR" for i in (6, 7, 8)}
    shade = HandOcclusion(meshes, "cpu")
    poses = torch.eye(4).repeat(6, 1, 1)
    expected = torch.tensor([0., (np.pi/(np.pi+1))*(np.pi/(np.pi+.5)),
                             1/((1+.0004/np.pi)*(1+.0002/np.pi))], dtype=torch.float32)
    torch.testing.assert_close(shade.visibility(poses, xyz)[:, 0], expected)
    poses[:3, 1, 3] = .02
    assert shade.visibility(poses, xyz)[1, 0] == 0
    poses[:, 1, 3] += .01
    assert shade.visibility(poses, xyz)[0, 0] > 0


def test_finger_reflections_use_nearby_fabric_and_leave_other_surfaces_alone():
    mesh = SimpleNamespace(vertices=np.zeros((2, 3), np.float32),
                           texture=np.full((4, 4, 3), [100, 180, 254], np.uint8))
    light = GarmentReflection({"target": mesh, "L_link7": mesh, "R_link8": mesh, "table": mesh}, "cpu")
    grid = light.distance2.reshape(light.size)
    i, j, k = (-light.origin/light.pitch).round().long()
    assert grid[i, j, k] == 0
    for distance in (1, 2):
        expected = (distance*light.pitch)**2
        torch.testing.assert_close(grid[i+distance, j-distance, k+distance], expected)
    assert grid[i, j, k+3] >= 1
    owner = torch.arange(4, dtype=torch.int32).repeat(32, 8)
    xyz = torch.zeros((32, 32, 3))
    rays = torch.zeros_like(xyz)
    rays[..., 0] = 1.
    raw = torch.full_like(xyz, .04)

    def sample(fresnel):
        return light.shade(owner, xyz, rays, raw, torch.full_like(xyz, .04),
                           torch.full((32, 32, 1), .8), torch.full_like(xyz, fresnel))

    near = sample(.04)
    grazing = sample(.6)
    assert (grazing[:, 1:3, 2] > near[:, 1:3, 2]).all()
    torch.testing.assert_close(grazing[:, [0, 3]], raw[:, [0, 3]])
    torch.testing.assert_close(near[:, [0, 3]], raw[:, [0, 3]])
    assert (near[:, 1:3, 2] > near[:, 1:3, 0]).all()
    light.update(torch.ones(2, 3))
    far = sample(.04)
    torch.testing.assert_close(sample(.6), far)
    assert (near[:, 1:3, 2] > far[:, 1:3, 2]).all()
    with pytest.raises(ValueError, match="FP32"):
        light.update(torch.zeros(3, 3, dtype=torch.float16))


def test_arm_housing_reflects_table_and_moving_fabric_without_relighting_fingers():
    mesh = SimpleNamespace(texture=np.full((1, 1, 3), [125, 190, 254], np.uint8),
                           vertices=np.array([[0., 0., .77]]))
    dark = SimpleNamespace(color=(.168,)*3)
    white = SimpleNamespace(color=(.8,)*3)
    light = GarmentReflection(dict(target=mesh, R_link6=dark, L_link7=dark, R_link3=white, table=dark), "cpu")
    table = torch.eye(4)
    table[:3, 3] = torch.tensor([0., -.05, .74])
    wood = torch.tensor([.2, .09, .07])
    owner = torch.tensor([[1, 1, 1, 1, 2, 3, 4, 0]], dtype=torch.int32)
    pos = torch.zeros((1, 8, 3))
    pos[..., 2] = 1.
    pos[0, 1, 0], pos[0, 2, 0] = .5, .8
    ray = torch.zeros_like(pos)
    ray[..., 2] = -1.
    ray[0, 3, 2] = 1.
    base = torch.full_like(pos, .005)
    args = (owner, pos, ray, base, torch.full_like(pos, .024), torch.full_like(pos[..., :1], .8),
            table, torch.tensor([.7, .55, .025]), wood)
    ambient = .25*base
    result = light.shade_arms(*args, ambient)
    tinted = light.shade_arms(*args, torch.zeros_like(ambient))
    torch.testing.assert_close(result[:, :2]-tinted[:, :2], ambient[:, :2]*(1-wood))
    torch.testing.assert_close(result[:, 2:], tinted[:, 2:])
    torch.testing.assert_close(result[:, 4:], base[:, 4:])
    torch.testing.assert_close(result[:, 2:4], 2*base[:, 2:4])
    torch.testing.assert_close(result[:, 1], ambient[:, 1]+wood*(2*base[:, 1]-ambient[:, 1]))
    assert result[0, 0, 2] > result[0, 0, 0]
    light.update(torch.tensor([[.5, 0., .77]]))
    shifted = light.shade_arms(*args, ambient)
    torch.testing.assert_close(shifted[:, 0], ambient[:, 0]+wood*(2*base[:, 0]-ambient[:, 0]))
    torch.testing.assert_close(shifted[:, 1], result[:, 0])


def test_table_coating_reduces_grazing_return_without_adding_diffuse_energy():
    cosines = torch.linspace(0., 1., 8193)
    transmission = _table_transmission(1., (1-cosines).pow(5))
    assert transmission[0] == 0 and transmission[-1] == pytest.approx(1.05)
    assert (transmission[1:] >= transmission[:-1]).all()
    assert torch.trapezoid(2*cosines*transmission, cosines) == pytest.approx(1., abs=1.e-6)


def test_fabric_filters_in_linear_light_and_dark_dye_retains_only_the_grazing_sheen():
    grid = np.array([[[0, 0, 255], [255, 0, 255]], [[255, 0, 255], [0, 0, 255]]], np.uint8)
    packed = _fabric_atlas(grid, 1)
    np.testing.assert_array_equal(packed, [[[186, 0, 255]]])
    assert packed.dtype == np.uint8
    base = torch.tensor([[0., 0., 0.], [.1, .2, .4], [1., 0., .5]])
    shadow = torch.tensor([[0.], [0.], [1.]])
    diffuse = torch.tensor([[0.], [.205*.4], [.205*.38]])
    torch.testing.assert_close(_fibre(base, shadow, torch.ones_like(shadow)), diffuse)
    torch.testing.assert_close(_fibre(base, shadow, torch.zeros_like(shadow)), diffuse+.05)


def test_fabric_footprint_uses_the_short_axis_of_the_perspective_projection():
    # A sloping surface with UV shear, a seam and a rotated camera.
    w, h = 6, 4
    x, y = np.meshgrid(np.arange(w)/8, np.arange(h)/16)
    grid = torch.tensor(np.r_[x[0], 0., y[:, 0], 0.], dtype=torch.float32)[None]
    camera = torch.eye(4)
    camera[:2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    normal = np.array([0., -.6, .8])
    planes = np.array([[1., .25, 0.], [0., .75, 0.]])
    attr = torch.tensor(np.r_[normal, planes.ravel(), 0., 0.], dtype=torch.float32).repeat(h, w, 1)
    attr[:, :3, 9:] = 17.

    def project(u, v):
        ray = np.stack([-v, u, np.ones_like(x)], axis=-1)
        depth = 1 / (ray @ normal)
        return ray, depth, (ray*depth[..., None]) @ planes.T

    def gradient(du, dv):
        return (project(x+du, y+dv)[2] - project(x-du, y-dv)[2])/.002

    dx, dy = gradient(.001/8, 0.), gradient(0., .001/16)
    minor = np.linalg.svd(np.stack([dx, dy], axis=-1), compute_uv=False)[..., 1]
    rays, depth, _ = project(x, y)
    got = _fabric_lod(attr, torch.Tensor(rays), torch.Tensor(depth), grid, camera, torch.eye(4))
    np.testing.assert_allclose(got, np.log2(minor*512/3), atol=1.e-5)
    attr.zero_()
    missing = _fabric_lod(attr, torch.Tensor(rays), torch.zeros(h, w), grid, camera, torch.eye(4))
    torch.testing.assert_close(missing, torch.zeros(h, w))


def test_minified_threads_preserve_linear_energy_wrap_and_leave_other_pixels_unchanged():
    texture = np.zeros((512, 512, 3), np.uint8)
    texture[:, ::2, 0] = 255
    texture[:, :, 1] = 255
    texture[256:, :256, 2] = 255
    mips = _fabric_mips(texture, lambda a: torch.as_tensor(a, dtype=torch.float32))
    uv = torch.tensor([[.25, .25], [-.75, 1.25], [.75, 0.], [0., .5], [.25, 1.]])
    mask = torch.tensor([True, True, True, True, False])
    base = torch.zeros(5, 3)
    actual = _minify_fabric(mips, uv, torch.tensor([.5, .5, 9., 0., 9.]), base, mask)
    expected = torch.tensor([[.25, .5, .5], [.25, .5, .5], [.5, 1., .25], [0., 0., 0.], [0., 0., 0.]])
    torch.testing.assert_close(actual, expected)


def test_contact_occlusion_only_dims_the_tables_ambient_diffuse_light():
    top = torch.tensor([False, True, True, True, True, True])[:, None]
    ao = torch.tensor([0., 0., 1., 0., .25, 1.])[:, None]
    facing = torch.tensor([.5, 0., 0., 1., 1., 1.])[:, None]
    shadow = torch.tensor([0., 0., 0., .5, .5, .5])[:, None]
    light = _studio_diffuse(top, ao, facing, shadow)
    torch.testing.assert_close(light[:3, 0], torch.tensor([.81, 0., .40]))
    direct = .82 * (1 - .58*.5)
    torch.testing.assert_close(light[3:, 0], direct + torch.tensor([0., .10, .40]))


def test_rough_panel_has_a_soft_horizon():
    from npu_surface import _panel_return

    direction = torch.tensor([0., -1., -.125]).repeat(3, 1)
    samples = torch.tensor([0., .5, 1.]).reshape(-1, 1)
    data = _panel_return(samples, direction, torch.tensor(.5), 4.)
    assert data[0].item() < 0 and data[2].item() > 0
    torch.testing.assert_close(data[1], torch.zeros_like(data[1]))
    torch.testing.assert_close(data[0], -data[2])
    torch.testing.assert_close(data, _panel_return(samples*2, direction, torch.tensor(.5), 8.))
    broad = _panel_return(samples, direction, torch.tensor(.8), 4.)
    assert (broad[[0, 2]].abs() < data[[0, 2]].abs()).all()
    sharp = _panel_return(samples, direction, torch.tensor(0.), 4.)
    assert torch.isfinite(sharp).all() and (sharp.abs() <= 1).all()


def test_flat_sheet_only_occludes_the_side_with_a_second_layer_and_follows_deformation():
    xy = np.mgrid[-10:11, -10:11].reshape(2, -1).T * .008
    base = np.column_stack((xy, np.zeros(len(xy)))).astype(np.float32)
    mesh = SimpleNamespace(texture=np.full((1, 1, 3), [64, 128, 192], np.uint8), vertices=base)
    field = GarmentReflection({"target": mesh}, "cpu")
    xyz = torch.zeros((1, 2, 3))
    normal = torch.tensor([[[0., 0., 1.], [0., 0., -1.]]])
    flat = field.fold_occlusion(xyz, normal)
    assert flat.shape == (1, 2, 1) and flat.max() < .01
    raised = base + np.array([[0., 0., .024]], np.float32)
    stack = torch.tensor(np.vstack((base, raised)))
    field.update(stack)
    cover = field.fold_occlusion(xyz, normal)
    assert cover[0, 0, 0] > .8 and cover[0, 1, 0] < .01
    shifted = torch.tensor([.017, -.07, .3])
    field.update(stack + shifted)
    torch.testing.assert_close(cover, field.fold_occlusion(xyz + shifted, normal))
    field.update(torch.tensor(base))
    torch.testing.assert_close(flat, field.fold_occlusion(xyz, normal))
    assert field.absorbed[0] > field.absorbed[2]
    color = (torch.tensor([64., 128., 192.])/255).pow(2.2)
    peak = color.max()
    torch.testing.assert_close(field.fill, 2*color*(1-peak) + .04*peak*(1-color))


def test_subvoxel_motion_interpolates_without_wrapping_to_the_other_edge():
    mesh = SimpleNamespace(texture=np.zeros((1, 1, 3), np.uint8),
                           vertices=np.array([[0., 0., 0.]], np.float32))
    field = GarmentReflection({"target": mesh}, "cpu")
    volume = torch.zeros(field.size)
    volume[18, 15, 10] = 1.
    field.fold_cover = volume.flatten()
    point = torch.tensor([[18., 15., 10.], [17.5, 14.5, 9.5], [19., 16., 11.], [-1., 15., 10.]])
    normal = torch.tensor([0., 0., 1.]).expand_as(point)
    xyz = field.origin + field.pitch * (point - 3.5 * normal)
    values = field.fold_occlusion(xyz, normal)
    torch.testing.assert_close(values[:, 0], torch.tensor([1., .125, 0., 0.]), atol=4.e-6, rtol=0.)


def test_white_fabric_has_no_additional_absorption_or_broad_fill():
    mesh = SimpleNamespace(texture=np.full((1, 1, 3), 255, np.uint8),
                           vertices=np.array([[0., 0., 0.]], np.float32))
    field = GarmentReflection({"target": mesh}, "cpu")
    torch.testing.assert_close(field.absorbed, torch.zeros(3))
    torch.testing.assert_close(field.fill, torch.zeros(3))


def test_prefilter_preserves_constant_radiance_and_single_roughness():
    image = np.full((128, 256, 3), [2., .1, 4.], np.float32)
    orm = np.full((16, 16, 3), 110, np.uint8)
    lobes, low, scale = _table_lobes(image, orm)
    assert np.isfinite(scale) and low == 110 / 255
    np.testing.assert_allclose(lobes[..., :3], image, atol=1.e-5)
    np.testing.assert_array_equal(lobes[..., :3], lobes[..., 3:])


def test_prefilter_wraps_across_the_seam_and_spreads_rough_reflections():
    image = np.zeros((128, 256, 3), np.float32)
    image[64, 0, 0] = 1.
    orm = np.array([[[255, 96, 0], [255, 124, 0]]], np.uint8)
    lobes, low, scale = _table_lobes(image, orm)
    assert low == 96 / 255 and abs((124 / 255 - low) * scale - 1) < 1.e-6
    assert lobes[64, 0, 0] > lobes[64, 0, 3] > 0
    assert lobes[64, 34, 0] < lobes[64, 34, 3]
    np.testing.assert_allclose(lobes[:, 1], lobes[:, -1], atol=1.e-8)


def test_directional_lookup_uses_separate_atlas_rows_for_wood():
    rng = np.random.default_rng(1)
    original = torch.tensor(rng.random((128*256, 6), dtype=np.float32))
    other = original + 2.
    atlas = torch.cat((original, other))
    points = torch.tensor([[[0., 0., 1.], [0., 1., 0.]], [[-1., 0., 0.], [1., 0., 0.]]])
    starts = torch.tensor([[0., 32768.], [32768., 0.]])
    values = _sky(atlas, points, starts)
    torch.testing.assert_close(values, _sky(original, points) + 2. * (starts > 0)[..., None])


def test_smith_visibility_is_bounded_and_unit_at_normal_incidence():
    nv = torch.linspace(0., 1., 257)[:, None]
    roughness = torch.tensor([[0., .25, .5, 1.]])
    result = _table_masking(nv, roughness)
    assert torch.isfinite(result).all()
    assert result.min() == 0 and result.max() <= 1.000001
    assert (torch.diff(result, dim=0) >= -1.e-6).all()
    assert (torch.diff(result, dim=1) <= 1.e-6).all()
    torch.testing.assert_close(result[-1], torch.ones(4))
    torch.testing.assert_close(result[:, -1], nv[:, 0])


def test_dark_finish_keeps_uniform_room_radiance():
    room = np.broadcast_to(np.float32([.1, .4, 1.3]), (128, 256, 3))
    np.testing.assert_allclose(_arm_lobe(room, .2), room, atol=3e-6)


def test_specular_light_rotates_with_source_and_retains_direct_energy():
    room = np.zeros((128, 256, 3), np.float32)
    room[64, 192] = [20., 40., 70.]
    result = _arm_lobe(room, .2)
    assert np.unravel_index(result[..., 0].argmax(), (128, 256)) == (64, 128)
    narrow = _dome_filter(room)(.2)[64, 192]
    wide = _dome_filter(room)(.5)[64, 192]
    np.testing.assert_allclose(_METAL_RETURN * result[64, 128],
                               narrow - wide + _METAL_RETURN * wide, rtol=1.e-5)
    np.testing.assert_allclose(_arm_lobe(np.roll(room, 128, axis=1), .2),
                               np.roll(result, 128, axis=1), atol=1.e-6)


def test_housing_offset_preserves_sky_and_wood():
    room = np.zeros((128, 256, 3), np.float32)
    room[64, 192] = [20., 40., 70.]
    paints = _arm_lobe(room, .2)
    atlas = torch.tensor(np.concatenate([np.full_like(paints, 1.), np.full_like(paints, 2.), paints]))
    rows = torch.cat((atlas, atlas), dim=-1).reshape(-1, 6)
    directions = torch.tensor([[0., 1., 0.]] * 3)
    output = _sky(rows, directions, torch.arange(3) * 32768.)
    torch.testing.assert_close(output[0], torch.ones(6))
    torch.testing.assert_close(output[1], torch.full((6,), 2.))
    torch.testing.assert_close(output[2, :3], torch.tensor(paints[63:65, 128].mean(0)))
    torch.testing.assert_close(output[2, :3], output[2, 3:])
