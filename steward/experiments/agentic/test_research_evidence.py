"""Offline tests using synthetic public cells only."""

import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import evidence96 as gate
import research_evidence as ev


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ResearchEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "workspace"
        train = json.loads((gate.ROOT / "train_v2.json").read_bytes())
        case = train["cases"][0]
        self.case = dict(
            case,
            group=case["benchmark"],
            success=False,
            official_success=False,
            infra_error=False,
            reason="agent_done",
            split="train",
            splitVersion="v2",
            trainSha256=gate.PANEL_SHA,
            manifestSha256=train["manifestSha256"],
            selection="panel",
            caseSha256=gate.digest(case),
            steps=71,
            limit=600,
            server_private="never-export-this",
        )
        self.tag = f"b-{case['benchmark']}-{case['index']}-try2"
        self.run = self.root / "runs" / self.tag
        self.run.mkdir(parents=True)
        save(self.run / "result.json", self.case)
        self.handle = "obs_" + ("f" * 32)
        self.cell = self.run / "perception-python" / self.handle
        inputs = self.cell / "inputs"
        data = inputs / "data"
        data.mkdir(parents=True)
        self.program = inputs / "program.py"
        self.packet = data / "f0.npz"
        self.program.write_bytes(b'result = {"center": [0.2, 0.3]}\n')
        features = {"1": {"bowl": 0.89}}
        self.rgb = np.arange(8 * 9 * 3, dtype="uint8").reshape((8, 9, 3))
        np.savez_compressed(
            self.packet,
            rgb=self.rgb,
            depth_mm=np.full((8, 9), 232, dtype="uint16"),
            K=np.eye(3),
            T_odom_camera=np.eye(4),
            stamp=0.75,
            camera=np.array("wrist"),
            sam_mask=np.ones((8, 9), dtype="uint8"),
            labels_json=np.array(json.dumps(features)),
            header=np.array("never-export-this"),
            instance_mask=np.ones((8, 9)),
            robot_json=np.array("never-export-this"),
            unrelated=np.array([{}], dtype=object),
        )
        self.pin()
        save(self.cell / "observation.json", dict(inputs=[self.handle]))
        save(self.cell / "result.json", dict(center=[0.2, 0.3]))
        Image.fromarray(self.rgb).save(self.cell / "view.png")
        self.row = dict(wall=4.2, ok=True, sam=True, frame=self.handle, extra="never-export-this")
        self.log("cells", self.row)
        self.log(
            "actions",
            dict(
                execution=dict(
                    stage="before_command",
                    waypoint=2,
                    command=dict(gripper="open", ignored=7),
                    internal="never-export-this",
                ),
                measured=dict(tcp=dict(p=[1.0, 2.0, 3.0]), unknown="never-export-this"),
                wall=5.3,
            ),
        )

    def pin(self):
        save(
            self.cell / "manifest.json",
            dict(program_sha256=digest(self.program), files={"f0.npz": digest(self.packet)}),
        )

    def log(self, name, *records):
        with (self.run / f"{name}.jsonl").open("w", encoding="utf8") as f:
            for row in records:
                f.write(json.dumps(row) + "\n")

    def collect(self, frames=None):
        return ev.collect_public(self.root, self.tag, frames)

    def unpack(self, files):
        return ev.materialize(self.work, self.tag, files)

    def test_exception_without_traceback(self):
        self.log("cells", dict(self.row, ok=False))
        save(self.cell / "observation.json", dict(reused_program_id="private"))
        file = self.cell / "error.txt"
        file.write_text("code exited 1: /home/private\nKeyError: 'missing_field'")

        def observation():
            return json.loads(base64.b64decode(self.collect()["index.json"]))["cells"][0]

        self.assertEqual(observation()["exception"], "KeyError: 'missing_field'")
        self.assertTrue(observation()["reuse"])
        file.write_text("KeyError: /home/private/secret")
        self.assertNotIn("exception", observation())

    def test_select_public_inputs_only_and_preserve_calibration(self):
        bundle = self.collect()
        dest = self.unpack(bundle)
        self.assertEqual(dest, self.work / "evidence" / self.tag)
        self.assertLess(len(json.dumps(bundle)), ev.MAX_WIRE)
        for name, encoded in bundle.items():
            data = base64.b64decode(encoded)
            self.assertEqual((dest / name).read_bytes(), data)
            self.assertNotIn(b"never-export-this", data)
        idx = json.loads((dest / "index.json").read_bytes())
        self.assertEqual(idx["cells"][0]["inputs"], [1])
        self.assertEqual(idx["cells"][0]["notes"], [])
        frame = dest / "frames/1"
        self.assertEqual((frame / "program.py").read_bytes(), self.program.read_bytes())
        self.assertEqual(json.loads((frame / "result.json").read_bytes())["center"], [0.2, 0.3])
        with np.load(frame / "f0.npz", allow_pickle=False) as arrays:
            self.assertEqual(
                set(arrays),
                {"rgb", "K", "T_odom_camera", "depth_mm", "camera", "stamp", "sam_mask", "labels_json"},
            )
            self.assertTrue(np.array_equal(arrays["rgb"], self.rgb))
            self.assertEqual(arrays["depth_mm"].dtype, np.uint16)
            self.assertEqual(float(arrays["stamp"]), 0.75)
            self.assertEqual(str(arrays["camera"]), "wrist")
            self.assertEqual(json.loads(str(arrays["labels_json"])), {"1": {"bowl": 0.89}})
        with Image.open(frame / "view.png") as image:
            self.assertTrue(np.array_equal(np.asarray(image), self.rgb))
        (cmd,) = json.loads((dest / "actions.json").read_bytes())
        self.assertEqual(cmd["command"], {"gripper": "open"})
        self.assertEqual(cmd["measured"], {"tcp": {"p": [1.0, 2.0, 3.0]}})

    def test_bad_tags_do_not_open_any_files(self):
        with patch.object(ev, "_read", side_effect=AssertionError):
            for tag in [
                "h-" + self.tag,
                "holdout",
                "validation-4",
                "../" + self.tag,
                "b-libero-00",
                "r1x",
                1,
            ]:
                with self.assertRaisesRegex(ValueError, ev.DENIED):
                    ev.collect_public(self.root, tag)

    def test_only_finished_matching_public_cases(self):
        with patch.object(ev, "_records", side_effect=AssertionError):
            for kv in [
                dict(split="validation"),
                dict(error="unexpected"),
                dict(reason="startup_error"),
                dict(official_success=True),
                dict(infra_error=True),
                dict(trainSha256="bad"),
                dict(caseSha256="bad"),
            ]:
                save(self.run / "result.json", dict(self.case, **kv))
                with self.assertRaisesRegex(ValueError, ev.DENIED):
                    self.collect()
            save(self.run / "result.json", self.case)
            other = "r02-robotwin-999-repeat"
            self.run.rename(self.run.parent / other)
            with self.assertRaisesRegex(ValueError, ev.DENIED):
                ev.collect_public(self.root, other)

    def test_legacy_missing_frames_and_unverified_inputs(self):
        self.packet.write_bytes(b"not trusted")
        self.program.unlink()
        bundle = self.collect()
        self.assertNotIn("frames/1/f0.npz", bundle)
        self.assertNotIn("frames/1/program.py", bundle)
        info = json.loads(base64.b64decode(bundle["index.json"]))
        self.assertIn("mismatched digest", " ".join(info["cells"][0]["notes"]))
        (self.run / "cells.jsonl").unlink()
        info = json.loads(base64.b64decode(self.collect()["index.json"]))
        self.assertTrue(info["notes"])
        self.assertEqual(info["cells"], [])

    def test_sensitive_payloads_and_malformed_arrays_are_omitted(self):
        self.program.write_text('API_KEY = "x"', encoding="utf-8")
        (self.cell / "result.json").write_bytes(b'{"authoriz\\u0061tion":"private"}')
        np.savez(self.packet, rgb=np.array([None], dtype=object))
        self.pin()
        self.assertEqual(set(self.collect()), {"frames/1/view.png", "index.json", "actions.json"})

    def test_ordinals_and_bounded_selection(self):
        self.log("cells", *([self.row] * 12))
        self.assertEqual(set(self.collect([])), {"actions.json", "index.json"})
        self.assertEqual(json.loads(base64.b64decode(self.collect()["index.json"]))["selected"], [1, 6, 12])
        self.assertIn("frames/7/program.py", self.collect([7]))
        for bad in ([0], [True], [13], [1, 1], list(range(1, 8)), "1"):
            with self.assertRaises(ValueError):
                self.collect(bad)
        with patch.object(ev, "BUDGET", 120):
            self.assertNotIn("frames/1/f0.npz", self.collect([1]))

    def test_no_traversal_or_tampered_inputs_on_import(self):
        payload = self.collect()
        for key in ("..", "frames/1/../bad", "/evil", "frames/1/program.py:ads", "frames\\1\\result.json"):
            with self.assertRaises(ValueError):
                self.unpack({**payload, key: "WA=="})
        with self.assertRaises(ValueError):
            self.unpack({**payload, "frames/1/program.py": "WA=="})
        with self.assertRaises(ValueError):
            ev.materialize(self.work, "h-" + self.tag, payload)
        self.assertFalse(self.work.exists())

    def test_linked_source_and_destination_are_blocked(self):
        bundle = self.collect()
        f = self.cell / "view.png"
        dest = self.work / "evidence" / self.tag
        dest.mkdir(parents=True)
        # The desktop sandbox disallows linking real files. Simulate the exact OS metadata.
        real_stat = Path.lstat

        def linked(p):
            if p == f:
                return SimpleNamespace(st_mode=ev.stat.S_IFREG, st_nlink=2)
            if p == dest:
                return SimpleNamespace(st_mode=ev.stat.S_IFLNK, st_nlink=1)
            return real_stat(p)

        with patch.object(Path, "lstat", linked):
            with self.assertRaises(ValueError):
                self.collect()
            with self.assertRaises(ValueError):
                self.unpack(bundle)
        self.assertFalse((dest / "actions.json").exists())


if __name__ == "__main__":
    unittest.main()
