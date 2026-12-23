"""Exercise the published v2.1 selectors without downloading assets or calling a policy."""

from collections import Counter
import json
from types import SimpleNamespace

import pytest

from steward import benchmark, benchmark_download as cdn
from steward.cli import main


@pytest.fixture
def published_scenes(tmp_path):
    raw = cdn.PACKAGED_SPLIT.read_bytes().replace(b"\r\n", b"\n")
    path = tmp_path / cdn.SPLIT_PATHS["v2.1"]
    path.parent.mkdir()
    path.write_bytes(raw)
    manifest = json.loads(raw)
    scenes = {name: {} for name in manifest["archived"]}
    for group, partitions in manifest["benchmarks"].items():
        for split in partitions.values():
            for entry in split:
                name = entry.get("scenario", group)
                keys = set(entry) - {"scenario"}
                if "task_name" in entry:
                    keys = {"suite", "task-id", "init"}
                params = scenes.get(name, {}).get("params", {}) | {k: "example" for k in keys}
                if name.startswith("libero"):
                    params["init"] = "0"
                scenes[name] = dict(params=params, port_only=name in manifest["port_only"])
    return scenes


def test_v21_protocol_and_source_distribution():
    data = json.loads(cdn.PACKAGED_SPLIT.read_bytes())
    protocol = data["libero_test"]["protocol"]
    assert (protocol["init_state_index"], protocol["episodes_per_task"]) == (0, 1)
    assert (protocol["max_steps"], protocol["control_freq_hz"], protocol["wall_timeout_s"]) == (600, 20, 720)
    assert protocol["image_resolution"] == [128, 128]
    assert data["metadata"]["libero"]["recommended_seeds"]["test_inits"] == "0"
    tasks = data["benchmarks"]["libero"]["test"]
    pro = Counter(row["suite"] for row in tasks[:150])
    assert len(pro) == 15 and set(pro.values()) == {10}
    assert {row["scenario"] for row in tasks[:150]} == {"libero-pro"}
    assert {row["scenario"] for row in tasks[150:]} == {"libero-plus"}


def test_v21_test_order_disjoint_views_and_fixed_initial_states(tmp_path, published_scenes):
    def select(group, split="test"):
        return benchmark._select(tmp_path, published_scenes, split, group)

    rows = select("libero")
    assert len(rows) == 350
    assert [r["index"] for r in rows] == list(range(350))
    assert all(r["holdout"] and r["splitVersion"] == "v2.1" for r in rows)
    assert all(r["params"]["init"] == "0" and r["fixed"] == ["init", "suite", "task-id"] for r in rows)
    pro, plus = select("libero-pro"), select("libero-plus")
    assert [r["liberoIndex"] for r in pro + plus] == list(range(350))
    assert len(pro) == 150 and len(plus) == 200
    assert plus[0]["index"] == 0 and plus[0]["params"]["task-id"] == "2"
    assert plus[0]["taskName"].endswith("_table_12")
    assert Counter(r["perturbation"] for r in pro) == {"lan": 40, "object": 40, "swap": 30, "task": 40}
    assert sorted(Counter(r["perturbation"] for r in plus).values()) == [28] * 3 + [29] * 4
    assert sorted(Counter(r["params"]["suite"] for r in plus).values()) == [50] * 4
    assert len({(r["scenario"], r["params"]["suite"], r["taskName"]) for r in rows}) == 350
    assert len(select("libero", "train")) == 104 and len(select("libero", "validation")) == 26
    assert len(select(None, "train")) == 407 and len(select(None, "validation")) == 102
    test = select(None)
    assert len(test) == 3545 and len([r for r in test if "liberoIndex" in r]) == 350
    assert [r for r in test if "liberoIndex" in r] == pro + plus
    with pytest.raises(benchmark.BenchmarkError, match="test-only"):
        select("libero-plus", "train")


def test_v21_cannot_select_another_initial_state_or_wrong_adapter_task(tmp_path, monkeypatch, published_scenes):
    cache = SimpleNamespace(split_version="v2.1", pins={"groups": {}}, prepare=lambda name: None)
    monkeypatch.setattr(benchmark, "_catalog", lambda args: (tmp_path, published_scenes, cache))
    monkeypatch.setattr(benchmark, "_missing", lambda root, spec: [])
    calls = []
    monkeypatch.setattr(benchmark, "_run_one", lambda *args: calls.append(args[-1]) or 0)
    args = ["--root", str(tmp_path), "up", "--scenario", "bench:libero",
            "--split-version", "v2.1", "--split", "test", "--index", "150"]
    assert main([*args, "--bench-set", "init=1"]) == 2
    assert not calls
    assert main(args) == 0
    row, = calls
    assert (row["scenario"], row["index"], row["sourceIndex"]) == ("bench:libero-plus", 150, 0)
    score = dict(task=row["taskName"], suite="libero_spatial", task_id=2, init=0)
    benchmark.check_libero_test(row, score)
    for key, bad in (("suite", "libero_10"), ("task", "renumbered"), ("init", 1), ("task_id", 7)):
        with pytest.raises(benchmark.BenchmarkError, match="task mismatch"):
            benchmark.check_libero_test(row, score | {key: bad})


def test_damaged_v21_never_silently_reverts_to_v2(tmp_path, published_scenes):
    (tmp_path / cdn.SPLIT_PATHS["v2.1"]).write_bytes(b"{}")
    (tmp_path / cdn.SPLIT_PATHS["v2"]).write_bytes(b"{}")
    with pytest.raises(cdn.DownloadError, match="SHA-256 mismatch"):
        benchmark._select(tmp_path, published_scenes, "test", "libero")
