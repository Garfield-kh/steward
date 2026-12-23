"""Bounded exports of public training cells. Absolute host paths and raw run trees never cross RPC."""

from __future__ import annotations

import base64
from collections import deque
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
import zipfile

from evidence96 import FIELDS, FRAME, public_case
from rsi_worker import JOB
from telemetry import END, flag, integer, number, obj

DENIED = "not_public_or_incomplete"
MAX_WIRE = 12 * 1024 * 1024
MAX_CELLS = 2048
# Keep a margin for base64 expansion and the index. Files are never partially copied.
BUDGET = 8 * 1024 * 1024
ASSET = re.compile(r"frames/([1-9][0-9]{0,3})/(f0\.npz|program\.py|result\.json|view\.png)")
SENSITIVE = re.compile(
    r"(?i)(?:api[-_ ]?key|password|authorization|access[-_ ]?token|secret[-_ ]?key|"
    r"private[-_ ]?key|bearer\s+\S+|\bsk-[a-z0-9_-]{12,}|"
    r"simulator[_-]?(?:state|mask)|instance[_-]?mask|ground[_-]?truth|"
    r"\b(?:holdout|verifier_only|validation_cases)\b|[a-z]:[/\\]|/(?:home|root|mnt|etc)/)"
)
PROOF = (
    *FIELDS,
    "group",
    "split",
    "splitVersion",
    "selection",
    "trainSha256",
    "caseSha256",
    "manifestSha256",
    "reason",
    "success",
    "official_success",
    "infra_error",
)


def _tag(tag):
    m = JOB.fullmatch(tag) if isinstance(tag, str) and len(tag) <= 120 else None
    if not m or m[1] or str(int(m[4])) != m[4]:
        raise ValueError(DENIED)
    return m[3], int(m[4])


def _eligible(tag, report):
    if not (
        isinstance(report, dict)
        and _tag(tag) == (report.get("group"), report.get("index"))
        and public_case(report, set())
        and flag(report.get("success")) is not None
        and report["success"] is report.get("official_success")
        and report.get("infra_error") is False
        and isinstance(report.get("reason"), str)
        and report["reason"] in END
        and not report.get("error")
    ):
        raise ValueError(DENIED)


def _safe(path):
    """Reject links, junctions and non-regular filesystem objects at every component."""
    if ".." in path.parts:
        raise ValueError(DENIED)
    for f in (path, *path.parents):
        try:
            st = f.lstat()
        except FileNotFoundError:
            continue
        if (
            stat.S_ISLNK(st.st_mode)
            or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(DENIED)
        if not stat.S_ISDIR(st.st_mode) and not (f == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1):
            raise ValueError(DENIED)


def _read(path, cap):
    _safe(path)
    try:
        with path.open("rb") as stream:
            data = stream.read(cap + 1)
            return data if len(data) <= cap else None
    except FileNotFoundError:
        return None


def _json(raw):
    if raw is not None:
        try:
            return json.loads(raw)
        except (ValueError, RecursionError):
            pass
    return None


def _dump(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _records(d, name, notes):
    raw = _read(d / name, 12 * 1024 * 1024)
    if raw is None:
        notes.append(f"{name} missing or over size limit")
        return
    for line in io.BytesIO(raw):
        row = _json(line)
        if not isinstance(row, dict):
            notes.append(f"{name} truncated or malformed")
            break
        yield row


def _kinematics(row):
    """Expose only numeric robot measurements, known gripper states and actuator fields."""

    def clean(v, depth=0):
        if type(v) in (int, float) and -1e12 < v < 1e12 or type(v) is bool:
            return v
        if isinstance(v, str) and v in ("open", "close", "closed", "moving", "unknown"):
            return v
        if depth < 4 and isinstance(v, list) and len(v) <= 64:
            return [clean(x, depth + 1) for x in v]
        if depth < 4 and isinstance(v, dict) and len(v) <= 64:
            return {
                k: clean(x, depth + 1)
                for k, x in v.items()
                if re.fullmatch(r"[a-zA-Z0-9_.-]{1,48}", k) and not SENSITIVE.search(k)
            }
        return None

    allowed = ("base", "tcp", "joints", "gripper", "grippers", "tcp_left", "tcp_right", "odometry", "stamp")
    return {key: clean(row[key]) for key in allowed if key in row}


def _actions(d, notes):
    out, size = deque(), 2
    for seq, record in enumerate(_records(d, "actions.jsonl", notes), 1):
        event = obj(record.get("execution"))
        stage = event.get("stage")
        if stage not in ("before_command", "tracking"):
            continue
        item = dict(
            seq=seq,
            wall=number(record.get("wall")),
            waypoint=integer(event.get("waypoint")),
            stage=stage,
            ticks=integer(record.get("clock_ticks")),
            command=_kinematics(obj(event.get("command"))),
            measured=_kinematics(obj(record.get("measured"))),
        )
        part = _dump(item)
        size += len(part) + 1
        out.append(part)
        while size > 512 * 1024 or len(out) > 1024:
            size -= len(out.popleft()) + 1
    if out and json.loads(out[0])["seq"] > 1:
        notes.append("actions.json contains only the newest bounded samples")
    return b"[" + b",".join(out) + b"]"


def _array(archive, name):
    # Decode only the requested array. Never allocate using unchecked .npy shape metadata.
    import numpy as np

    entry = archive.getinfo(name + ".npy")
    if entry.file_size > 12 * 1024 * 1024:
        raise ValueError("oversized input")
    with archive.open(entry) as src:
        fmt = np.lib.format
        version = fmt.read_magic(src)
        if version not in ((1, 0), (2, 0)):
            raise ValueError("unsupported array format")
        header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, order, dtype = header(src)
        size = math.prod(shape) * dtype.itemsize
        if (
            len(shape) > 3
            or any(n <= 0 or n > 8192 for n in shape)
            or dtype.kind not in "uifU"
            or dtype.itemsize <= 0
            or size > 12 * 1024 * 1024
            or size + src.tell() != entry.file_size
        ):
            raise ValueError("invalid public array")
        return np.frombuffer(src.read(), dtype=dtype).reshape(shape, order="F" if order else "C")


def _frame(raw):
    """Allowlist actual image/calibration arrays. Never load headers or simulator masks."""
    import numpy as np

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        keys = archive.namelist()
        if len(keys) > 48 or len(set(keys)) != len(keys):
            raise ValueError("invalid packet")
        x = {k: _array(archive, k) for k in ("rgb", "depth_mm", "K", "T_odom_camera")}
        rgb, depth = x["rgb"], x["depth_mm"]
        if (
            depth.ndim != 2
            or depth.dtype != np.uint16
            or rgb.shape != depth.shape + (3,)
            or rgb.dtype != np.uint8
            or x["K"].shape != (3, 3)
            or x["T_odom_camera"].shape != (4, 4)
            or not all(x[k].dtype.kind in "fiu" and np.isfinite(x[k]).all() for k in ("K", "T_odom_camera"))
        ):
            raise ValueError("invalid RGB-D geometry")
        if "stamp.npy" in keys:
            stamp = _array(archive, "stamp")
            if stamp.ndim or stamp.dtype.kind not in "fiu" or not np.isfinite(stamp):
                raise ValueError("invalid stamp")
            x["stamp"] = stamp
        if "camera.npy" in keys:
            camera = _array(archive, "camera")
            if (
                camera.ndim
                or not re.fullmatch(r"[\w./:-]{1,120}", str(camera))
                or SENSITIVE.search(str(camera))
            ):
                raise ValueError("invalid camera")
            x["camera"] = camera
        if "sam_mask.npy" in keys:
            mask = _array(archive, "sam_mask")
            if mask.shape != depth.shape or mask.dtype.kind not in "ui":
                raise ValueError("invalid mask")
            x["sam_mask"] = mask
            if "labels_json.npy" in keys:
                packed = _array(archive, "labels_json")
                if packed.ndim or packed.nbytes > 1024 * 1024:
                    raise ValueError("oversized labels")
                labels = json.loads(str(packed))
                if not isinstance(labels, dict) or len(labels) > 1024:
                    raise ValueError("invalid labels")
                clean = {}
                for key, scores in labels.items():
                    if not re.fullmatch(r"\d{1,8}", key):
                        continue
                    clean[key] = {
                        k: v
                        for k, v in obj(scores).items()
                        if re.fullmatch(r"[\w .-]{1,96}", k)
                        and not SENSITIVE.search(k)
                        and number(v) is not None
                        and v <= 1
                    }
                x["labels_json"] = np.array(_dump(clean).decode())
    buf = io.BytesIO()
    np.savez_compressed(buf, **x)
    return buf.getvalue()


def _view(raw):
    from PIL import Image

    buf = io.BytesIO()
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
        if max(image.size) > 960:
            raise ValueError("oversized diagnostic")
        image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _artifacts(cell, row):
    manifest = obj(_json(_read(cell / "manifest.json", 32768)))
    artifacts = {}
    notes = row["notes"] = []
    for name, rel, expected in (
        ("f0.npz", "inputs/data/f0.npz", obj(manifest.get("files")).get("f0.npz")),
        ("program.py", "inputs/program.py", manifest.get("program_sha256")),
        ("result.json", "result.json", None),
        ("view.png", "view.png", None),
    ):
        raw = _read(
            cell / rel,
            16 * 1024 * 1024 if name == "f0.npz" else 4 * 1024 * 1024 if name == "view.png" else 256 * 1024,
        )
        if raw is None:
            if name != "view.png":
                notes.append(name + " missing or oversized")
            continue
        if name in ("f0.npz", "program.py") and _sha(raw) != expected:
            notes.append(name + " unverified; missing manifest or mismatched digest")
            continue
        try:
            if name == "f0.npz":
                row["input_sha256"] = expected
                raw = _frame(raw)
            elif name == "view.png":
                raw = _view(raw)
            else:
                if name == "result.json":
                    raw = _dump(json.loads(raw))
                if SENSITIVE.search(raw.decode("utf8")):
                    notes.append(name + " unavailable due to sensitive fields")
                    continue
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            OverflowError,
            RecursionError,
            EOFError,
            zipfile.BadZipFile,
        ):
            notes.append(name + " unusable")
            continue
        artifacts[name] = raw
    return artifacts


def _failure(cell):
    """Extract the exception, never a traceback or host path."""
    for name in ("commit-error.txt", "error.txt"):
        raw = _read(cell / name, 8192)
        if raw:
            lines = raw.decode("utf8", "replace").strip().splitlines()
            if lines:
                tail = lines[-1].strip()[:360]
                if (
                    re.match(r"^(?:[A-Za-z]{1,32}Error|perception transaction rejected):", tail)
                    and not SENSITIVE.search(tail)
                    and not re.search(r"/[\w.-]+/", tail)
                ):
                    return tail
    return None


def collect_public(root: Path, tag: str, frames: list[int] | None = None) -> dict[str, str]:
    """Encode one public RPC response. Frame numbers are 1-based Python cell ordinals."""
    _tag(tag)
    d = Path(root) / "runs" / tag
    report = _json(_read(d / "result.json", 256 * 1024))
    _eligible(tag, report)
    notes, cells = [], []
    for i, row in enumerate(_records(d, "cells.jsonl", notes), 1):
        if i > MAX_CELLS:
            notes.append("index capped at 2048 cells")
            break
        cell = dict(n=i, ok=flag(row.get("ok")), sam=flag(row.get("sam")), wall=number(row.get("wall")))
        handle = row.get("frame")
        if isinstance(handle, str) and FRAME.fullmatch(handle):
            cell["frame"] = handle
        cells.append(cell)
    if frames is None:
        frames = list(dict.fromkeys((1, (len(cells) + 1) // 2, len(cells)))) if cells else []
    if (
        not isinstance(frames, list)
        or len(frames) > 6
        or any(type(n) is not int or not 1 <= n <= len(cells) for n in frames)
        or len(set(frames)) != len(frames)
    ):
        raise ValueError("Choose up to six distinct 1-based cell numbers from index.json")
    files = {"actions.json": _actions(d, notes)}
    used = len(files["actions.json"])
    numbers = {x["frame"]: x["n"] for x in cells if "frame" in x}
    for n in frames:
        row = cells[n - 1]
        if "frame" not in row:
            row["notes"] = ["no recorded public frame handle"]
            continue
        cell = d / "perception-python" / row["frame"]
        observation = obj(_json(_read(cell / "observation.json", 32768)))
        if "reused_program_id" in observation:
            row["reuse"] = True
        if not row.get("ok") and (message := _failure(cell)):
            row["exception"] = message
        inputs = observation.get("inputs")
        if isinstance(inputs, list) and len(inputs) <= 5:
            row["inputs"] = [numbers.get(k) if isinstance(k, str) else None for k in inputs]
        for name, data in _artifacts(cell, row).items():
            if used + len(data) > BUDGET:
                row["notes"].append(name + " excluded by byte budget; request this cell alone")
                continue
            files[f"frames/{n}/{name}"] = data
            used += len(data)
    if not cells:
        notes.append("no archived Python cells available")
    index = dict(
        tag=tag,
        report={k: report.get(k) for k in PROOF},
        steps=integer(report.get("steps")),
        limit=integer(report.get("limit")),
        selected=frames,
        cells=cells,
        notes=notes,
        sha256={k: _sha(v) for k, v in files.items()},
    )
    files["index.json"] = _dump(index)
    encoded = {k: base64.b64encode(v).decode("ascii") for k, v in files.items()}
    if len(_dump(encoded)) > MAX_WIRE:
        raise ValueError("Public evidence exceeds RPC budget")
    return encoded


def materialize(root: Path, tag: str, files: dict[str, str]) -> Path:
    """Verify all paths, lengths and digests before writing evidence/<tag> in a workspace."""
    _tag(tag)
    if (
        not isinstance(files, dict)
        or not {"index.json", "actions.json"} <= files.keys()
        or len(files) > 26
        or any(type(v) is not str for v in files.values())
        or sum(map(len, files.values())) > MAX_WIRE
    ):
        raise ValueError("Invalid public evidence bundle")
    payload = {}
    for k, v in files.items():
        if not isinstance(k, str) or (k not in ("index.json", "actions.json") and not ASSET.fullmatch(k)):
            raise ValueError("Unexpected public artifact path")
        payload[k] = base64.b64decode(v, validate=True)
    index = obj(_json(payload.pop("index.json")))
    _eligible(tag, index.get("report"))
    if index.get("tag") != tag or index.get("sha256") != {k: _sha(v) for k, v in payload.items()}:
        raise ValueError("Mismatched public evidence digest")
    payload["index.json"] = base64.b64decode(files["index.json"], validate=True)
    dest = Path(root) / "evidence" / tag
    for k in payload:
        _safe(dest / k)
    for k, data in payload.items():
        path = dest / k
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _safe(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    return dest
