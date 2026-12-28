"""Synthetic records exercise local extraction without network or benchmark files."""
import hashlib
import sys

import numpy as np
import pytest

import hybrid_reference as hybrid
from replay_hybrid import main, read_record, run


def test_rejects_wrong_layout_or_bytes_before_parquet_read(tmp_path):
    path = tmp_path / "local.parquet"
    path.write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="layout index"):
        hybrid.load_hybrid(path, 4)
    with pytest.raises(ValueError, match="SHA-256"):
        hybrid.load_hybrid(path, 1)


@pytest.mark.parametrize("bad", [None, "action.control_step", "observation.physics_step", "action.valid"])
def test_one_action_includes_both_reset_and_terminal_states(tmp_path, monkeypatch, bad):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    reset = ([0.]*6 + [1.])*2
    states = [reset, [.25]*14]
    data = {"episode_index": [7, 7], "task_index": [38, 38], "frame_index": [0, 1],
            "observation.control_step": [0, 1], "observation.physics_step": [0, 10],
            "observation.sim_time": [0., .04], "action.control_step": [1, -1],
            "action.valid": [True, False], "observation.native_complete": [False, True],
            "observation.native_success": [False, True], "action": [[.5]*14, [np.nan]*14],
            "observation.state": states, "observation.state_npz": states,
            "action.source": [0, -1], "action.decision_index": [0, -1]}
    if bad:
        data[bad][0] = data[bad][1]
    path = tmp_path / "local.parquet"
    pq.write_table(pa.table(data), path)
    entry = dict(episode=7, task_id=38, steps=1, parquet=hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setitem(hybrid.RECORDS, "stack_blocks", [None, entry])
    if bad:
        with pytest.raises(ValueError, match="time sequence"):
            hybrid.load_hybrid(path, 1)
        return
    result = hybrid.load_hybrid(path, 1)
    np.testing.assert_array_equal(result["actions"], [[.5]*14])
    np.testing.assert_array_equal(result["states"], states)
    np.testing.assert_array_equal(result["physics_steps"], [0, 10])


def test_replay_checks_numeric_payload_before_initializing_the_backend(tmp_path):
    path = tmp_path / "edited.npz"
    np.savez(path, actions=np.zeros((247, 14)), states=np.zeros((248, 14)), success=np.ones(248))
    with pytest.raises(ValueError, match="Unexpected control record"):
        read_record(path, 1)


def test_replay_compares_next_arm_state_and_limited_commands_through_termination(monkeypatch):
    import replay_hybrid

    class Episode:
        steps = 0
        done = success = False

        def step(self, action):
            assert action["right_arm_joint_state"] == [.2] * 6
            self.steps += 1
            self.done = self.success = True

        def evidence(self):
            return dict(physics_device="npu:0", render_device="npu:0", physics_steps=10, render_frames=0,
                        solver="ascendc-x5-impulses", kernel_sha256="a"*64,
                        view=dict(device="npu:0", raster="ascendc-t2", frames=0))

        def drive_openings(self):
            return np.array([.017, .044])

    backend = Episode()
    backend.engine = backend.world = backend
    monkeypatch.setattr(replay_hybrid, "sample", lambda _: dict(joints=np.array([.3]*6+[0., 0.]+[.1]*6+[0., 0.])))
    states = np.array([[0.]*14, [.3]*6+[.5]+[.1]*6+[1.], [0.]*14])
    report, trace = run(backend, np.full((2, 14), .2), states, True, [-.01, .044])
    assert report["stacked"] and report["controls"] == 1 and report["available"] == 2
    assert report["drive_rms_mm"] == pytest.approx(0)
    assert report["arm_rms_rad"] == 0
    assert trace["joints"].shape == (1, 16)
    with pytest.raises(ValueError, match="fresh"):
        run(backend, np.full((2, 14), .2), states, True, [-.01, .044])


def test_pinned_cases_separate_tasks_and_layouts():
    assert hybrid.case("stack_blocks", 1)["episode"] == 117
    assert hybrid.case("fold_clothes", 1)["episode"] == 36
    assert hybrid.case("stack_blocks_by_language", 1)["episode"] == 120
    for task, index in [("missing", 0), ("stack_blocks", -1), ("fold_clothes", False)]:
        with pytest.raises(ValueError, match="layout index"):
            hybrid.case(task, index)


def test_replay_rejects_cross_task_payload_and_flag_truncation(monkeypatch, tmp_path):
    path = tmp_path / "record.npz"
    actions, states = np.zeros((1, 14)), np.ones((2, 14))
    digest = hashlib.sha256(actions.tobytes()+states.tobytes()+bytes([0, 1])).hexdigest()
    monkeypatch.setitem(hybrid.RECORDS, "fold_clothes", [dict(steps=1, arrays=digest)])
    np.savez(path, actions=actions, states=states, success=[0, 1])
    assert read_record(path, 0, "fold_clothes")[2]
    with pytest.raises(ValueError, match="control record"):
        read_record(path, 0, "stack_blocks")
    np.savez(path, actions=actions, states=states, success=[0, 257])
    with pytest.raises(ValueError, match="success flags"):
        read_record(path, 0, "fold_clothes")


def test_fold_replay_saves_post_step_vertices_and_checks_cloth_device():
    from types import SimpleNamespace
    from compare_isaac import validate_evidence

    class Episode:
        done = success = False
        steps = 0
        engine = SimpleNamespace(
            frames={name: np.eye(4) for name in ("L_link6", "R_link6")},
            vertices=np.zeros((2, 3)), cloth=SimpleNamespace(counts=[0, 0]),
            world=SimpleNamespace(drive_openings=lambda: np.ones(2)), goal=SimpleNamespace(violation=False))

        def step(self, action):
            self.steps += 1
            self.engine.vertices[:] = self.steps

        def state(self):
            return {f"{s}_joint{i}": (s == "L") for s in "RL" for i in range(1, 9)}

        def evidence(self):
            return dict(physics_device="npu:0", render_device="npu:0", physics_steps=20, render_frames=9,
                        solver="ascendc-x5-garment", kernel_sha256="a"*64,
                        view=dict(device="npu:0", raster="ascendc-t2", frames=9),
                        cloth=dict(device="npu:0", kernel_sha256="b"*64, microsteps=440, microstep_s=.002))

    samples = []

    class Capture:
        frames = [0, 1, 2]

        def observe(self, backend, *, last):
            samples.append((backend.steps, last))

        def finish(self):
            return dict(pairs=9)

    states = np.array([[1.]*7+[0.]*6+[1.]]*3)
    report, trace = run(Episode(), np.zeros((2, 14)), states, True, [0, 1], garment=True, capture=Capture())
    assert samples == [(0, False), (1, False), (2, True)]
    assert report["arm_rms_rad"] == 0 and report["rgb"]["pairs"] == 9
    assert not report["violation"] and not report["official"] and not report["done"]
    np.testing.assert_array_equal(trace["vertices"][:, 0, 0], [1, 2])
    for key, value in [("device", "cpu"), ("microsteps", 40), ("kernel_sha256", ""), ("microstep_s", .004)]:
        evidence = Episode().evidence()
        evidence["cloth"][key] = value
        with pytest.raises(ValueError, match="settle"):
            validate_evidence("isaac-npu", evidence, 2, 3, garment=True)


@pytest.mark.parametrize("fault", [None, "digest", "cadence", "stride", "order", "dimensions", "short", "extra"])
def test_video_pairs_decode_reset_through_unused_suffix(tmp_path, monkeypatch, fault):
    from contextlib import ExitStack, nullcontext
    import sys
    from types import SimpleNamespace
    from hybrid_video import VideoPairs, VIEWS

    opened = []

    class Stream:
        closed = False
        index = 0

        def __init__(self, path):
            opened.append(self)

        def isOpened(self):
            return True

        def get(self, key):
            return 30 if fault == "cadence" else 25

        def read(self):
            n = {"short": 2, "extra": 4}.get(fault, 3)
            if self.index == n:
                return False, None
            self.index += 1
            bgr = np.zeros((480, 639 if fault == "dimensions" else 640, 3), np.uint8)
            bgr[..., 2] = self.index
            return True, bgr

        def release(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(VideoCapture=Stream, CAP_PROP_FPS=5))
    cameras, videos = [], []
    for source, name in VIEWS:
        folder = tmp_path / "videos" / f"observation.images.{source}" / "chunk-000"
        folder.mkdir(parents=True)
        (folder / "file-007.mp4").write_bytes(b"test")
        videos.append(hashlib.sha256(b"test" if fault != "digest" else b"edited").hexdigest())
        cameras.append(dict(id=name, width=640, height=480, fovy=60))
    backend = SimpleNamespace(steps=0, capture=lambda *_: (np.zeros((480, 640, 3), np.uint8), None))
    entry = dict(steps=2, videos=videos, episode=7)
    with pytest.raises(ValueError) if fault else nullcontext(), ExitStack() as stack:
        pairs = VideoPairs(tmp_path, entry, tmp_path, 0 if fault == "stride" else 25, dict(cameras=cameras), stack)
        pairs.observe(backend, last=False)
        backend.steps = 2 if fault == "order" else 1
        pairs.observe(backend, last=True)
        result = pairs.finish()
        assert result["frames"] == [0, 1] and result["overall"]["mae_255"] == .5
        assert (tmp_path / "candidate/cam_head_1.png").exists()
        assert not (tmp_path / "candidate/cam_head_2.png").exists()
        from PIL import Image
        with Image.open(tmp_path / "reference/cam_head_1.png") as saved:
            assert saved.getpixel((0, 0)) == (2, 0, 0)
    assert all(s.closed for s in opened)
    if fault:
        assert not (tmp_path / "rgb.csv").exists()


@pytest.mark.parametrize("backend, video, value, message", [
    ("isaac-npu", [], "1", "requires"),
    ("isaac-cpu", ["--video-root", "."], "1", "requires"),
    *(("isaac-npu", ["--video-root", "."], v, "finite and nonnegative") for v in ("-1", "nan", "inf")),
])
def test_overhead_light_requires_a_valid_npu_video_comparison(monkeypatch, capsys, backend, video, value, message):
    monkeypatch.setattr(sys, "argv", ["replay_hybrid", "unused.npz", "--layout", "0", "--backend", backend,
                                      "--out", "unused", "--overhead-irradiance", value, *video])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
