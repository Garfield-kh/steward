"""Console categories share the published split manifest's zero-based selectors."""

from collections import Counter
from importlib.resources import files
import json

import pytest

from steward.net import HttpError, call
from steward.world import server


def test_console_serves_the_packaged_taxonomy_independently_of_the_benchmark_installation(tmp_path, monkeypatch):
    host = server.StewardHost(tmp_path).start()
    try:
        url = host.wca.url + "/console/benchmark/taxonomy"
        assert call("GET", url) == json.loads(files("steward").joinpath("world", "scene_taxonomy.json").read_bytes())
        monkeypatch.setattr(server, "CONSOLE_HTML", tmp_path / "console.html")
        with pytest.raises(HttpError) as error:
            call("GET", url)
        assert error.value.status == 503
        assert call("GET", host.wca.url + "/console/benchmark/status")["status"] == "idle"
    finally:
        host.stop()


def test_scene_taxonomy_covers_the_published_splits():
    package = files("steward")
    pins = json.loads(package.joinpath("benchmark_downloads.json").read_bytes())
    data = json.loads(package.joinpath("world", "scene_taxonomy.json").read_bytes())
    assert data["revision"] == pins["split"]
    assert set(data["groups"]) == set(pins["groups"]) | {"steward"}
    labels, variants = data["labels"], data["variants"]
    assert len(set(data["environments"])) == len(data["environments"]) == 6
    assert len(set(data["tasks"])) == len(data["tasks"]) == 13
    assert len(set(variants)) == len(variants) and all(variants)
    cells, used, totals = Counter(), set(), Counter()
    for name, splits in data["groups"].items():
        assert set(splits) == ({"test"} if name == "vlabench" else {"train", "validation", "test"})
        for split, entries in splits.items():
            assert entries
            totals[split] += len(entries)
            for label_id, variant_id in entries:
                assert type(label_id) is int and 0 <= label_id < len(labels)
                assert type(variant_id) is int and 0 <= variant_id < len(variants)
                used.add(label_id)
                label = labels[label_id]
                cells[label["environment"], label["task"]] += 1
    assert totals == {"train": 6910, "validation": 3453, "test": 3616}
    assert len(used) == len(labels)
    for label in labels:
        assert set(label) == {"environment", "task", "zone", "description", "template"}
        assert all(isinstance(value, str) and value.strip() for value in label.values())
        assert label["environment"] in data["environments"]
        assert label["task"] in data["tasks"]
    assert len({label["template"] for label in labels}) == 679
    assert len(cells) == 47
    assert cells["通用桌面", "按位置选取"] == 2442


def test_scene_taxonomy_distinguishes_templates_from_their_instances():
    data = json.loads(files("steward").joinpath("world", "scene_taxonomy.json").read_bytes())

    def lookup(name, split, index):
        label_id, variant_id = data["groups"][name][split][index]
        return data["labels"][label_id], data["variants"][variant_id]

    base, variant = lookup("libero", "train", 0)
    assert base["template"] == "libero/libero_spatial/5" and variant == "基准"
    assert lookup("libero-plus", "train", 0) == (base, "相机视角")
    assert lookup("steward", "validation", 9)[0]["template"] == "steward/test-table-cleanup"
    assert lookup("metaworld", "train", 25)[0]["template"] == "metaworld/bin-picking-v3"
    assert lookup("vlabench", "test", 350)[0]["template"] == "vlabench/select_painting"
    bathroom, _ = lookup("molmospaces", "train", 0)
    kitchen, _ = lookup("molmospaces", "test", 0)
    assert bathroom["template"] == kitchen["template"]
    assert bathroom["environment"] != kitchen["environment"]
