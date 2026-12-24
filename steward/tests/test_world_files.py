"""Mounted World assets stay read-only and authored scenarios keep precedence."""

import json
from pathlib import Path
import shutil

import pytest

from steward import benchmark_download as catalog
from steward.assets import open_meshes, world_files
from steward.authoring.service import AuthoringService


@pytest.fixture
def mount(tmp_path, monkeypatch):
    root = tmp_path / "bench"
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(catalog, "_open", lambda *a, **kw: pytest.fail("unexpected download"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return root / catalog.WORLD


def test_generated_meshes_use_mounted_sources_and_local_cache(mount, tmp_path, monkeypatch):
    source = mount / "assets/visual/gso/salad_plate"
    shutil.copytree(world_files._VISUAL / "gso/salad_plate", source)
    before = sorted(mount.rglob("*"))
    plate = open_meshes.plate_mesh(0.12, 0.02, [1, 1, 1, 1])
    assert Path(plate["textureFile"]).parent == source
    wall = open_meshes.surface_mesh((2.0, 1.0, 0.1), {}, "wall")
    for mesh in (plate, wall):
        path = Path(mesh["ref"])
        assert path.is_relative_to(tmp_path / "cache") and path.stat().st_size > 0
    assert sorted(mount.rglob("*")) == before
    monkeypatch.setenv("XDG_CACHE_HOME", str(mount / "cache"))
    with pytest.raises(ValueError, match="XDG_CACHE_HOME"):
        open_meshes.plate_mesh(0.10, 0.02, [1, 1, 1, 1])
    assert sorted(mount.rglob("*")) == before


def test_console_and_gallery_include_published_variants_once(mount, tmp_path):
    from render_world_gallery import installed_names

    root = tmp_path / "local"
    service = AuthoringService(root)
    records = mount / "data/scenarios"
    records.mkdir(parents=True)
    scenes = mount / "data/scenes"
    scenes.mkdir()
    variants = {name for name in json.loads(catalog.PINS.read_bytes())["worlds"]
                if name.startswith("open-") or name.endswith("-open")}
    for name in variants | {"private-open"}:
        (records / f"{name}.json").write_text(json.dumps(
            {"name": name, "scene": "example", "task": "mounted", "robots": []}))
    (scenes / "example.json").write_text('{"entities": []}')
    assert variants == world_files.mounted_variants()
    assert variants <= {row["name"] for row in service.scenario_catalog()}
    assert service.load_scenario("puzzle-cat-open")["task"] == "mounted"
    (root / "scenarios/puzzle-cat-open.json").write_text('{"scene": "copy", "task": "authored", "robots":[]}')
    (root / "scenes/copy.json").write_text('{"entities": []}')
    assert service.load_scenario("puzzle-cat-open")["task"] == "authored"
    names = installed_names(root)
    assert len(names) == len(set(names)) == 75
    assert variants <= set(names) and "private-open" not in names


def test_unmounted_gallery_includes_public_worlds_without_fetching(mount, tmp_path, monkeypatch):
    from render_world_gallery import installed_names
    from steward.authoring.imported_kitchens import SCENARIOS

    monkeypatch.delenv("STEWARD_BENCH_ROOT")
    monkeypatch.setattr(catalog, "MOUNT", tmp_path / "absent")
    root = tmp_path / "empty"
    published = set(json.loads(catalog.PINS.read_bytes())["worlds"])
    names = installed_names(root)
    assert set(names) == published | set(SCENARIOS)
    assert len(names) == len(set(names))
    (root / "scenarios").mkdir(parents=True)
    (root / "scenarios/puzzle-cat-open.json").write_text("{}")
    assert installed_names(root) == names


def test_only_geometry_files_relocate_under_the_installation(mount):
    old = "/home/steward-benchmarks/sources/steward/assets/visual/dish.obj"
    texture = "/mnt/sfs_steward/steward-benchmarks/sources/steward/assets/open-objects/dish.png"
    geom = {"kind": "mesh", "ref": old, "textureFile": texture}
    keep = {"kind": "mesh", "ref": "/home/steward-benchmarks/other/dish.obj"}
    link = {"geometry": {"visual": [geom, keep], "collision": [geom]}}
    scene = {"note": old, "entities": [{"body": {"links": [link]}}]}
    mount.mkdir(parents=True)
    path = mount / "sample.json"
    path.write_text(json.dumps(scene))
    relocated = world_files.read_world_scene(path)
    geometry = relocated["entities"][0]["body"]["links"][0]["geometry"]
    assert geometry["visual"][0] == geometry["collision"][0] == {
        "kind": "mesh", "ref": str(mount / "assets/visual/dish.obj"),
        "textureFile": str(mount / "assets/open-objects/dish.png")}
    assert geometry["visual"][1] == keep and relocated["note"] == old
    assert json.loads(path.read_bytes()) == scene
    geom["ref"] = old.replace("dish.obj", "../secret.obj")
    path.write_text(json.dumps(scene))
    with pytest.raises(catalog.DownloadError):
        world_files.read_world_scene(path)


def test_gallery_never_bootstraps_missing_scenarios_on_the_mount(mount):
    from preview_worlds import build_world

    with pytest.raises(ValueError, match="No installed scenario"):
        build_world("phase0-kitchen", mount / "data")
    assert not mount.exists()
