"""Pair H.264 observations and simulated RGB by control index, starting at reset."""

import csv
import hashlib

import numpy as np

from port import camera_specs


# The LeRobot export calls the fixed X5 head camera cam_high.
VIEWS = (("cam_high", "cam_head"), ("cam_left_wrist", "cam_left_wrist"),
         ("cam_right_wrist", "cam_right_wrist"))


class VideoPairs:
    """Decode all three streams sequentially, including skipped samples and unused suffixes."""
    def __init__(self, root, entry, out, every, profile, stack):
        import cv2

        if type(every) is not int or every <= 0:
            raise ValueError("Expected a positive integer video stride")
        self.readers = {}
        self.n = entry["steps"] + 1
        self.out = out
        self.every = every
        self.frames = []
        self.next = 0
        self.rows = []
        self.specs = camera_specs(profile)
        for (source, name), digest in zip(VIEWS, entry["videos"], strict=True):
            video = root / "videos" / f"observation.images.{source}" / "chunk-000" / f"file-{entry['episode']:03d}.mp4"
            with video.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Wrong Hybrid video for {name}")
            cap = cv2.VideoCapture(str(video))
            stack.callback(cap.release)
            if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), 25., rtol=0., atol=1e-6):
                raise ValueError(f"Expected a 25 Hz video for {name}")
            self.readers[name] = cap
        for folder in ("reference", "candidate"):
            (out / folder).mkdir()

    def _read(self):
        images = {}
        for name, cap in self.readers.items():
            ok, bgr = cap.read()
            if not ok or bgr is None or bgr.shape != (480, 640, 3) or bgr.dtype != np.uint8:
                raise ValueError(f"Invalid video sample {self.next} for {name}")
            images[name] = bgr[..., ::-1]
        self.next += 1
        return images

    def observe(self, backend, *, last):
        from PIL import Image

        step = backend.steps
        if step != self.next or step >= self.n:
            raise ValueError("Expected one consecutive observation per control including reset")
        real = self._read()
        if step % self.every and not last:
            return
        self.frames.append(step)
        for name, ref in real.items():
            rgb, _ = backend.capture(name, self.specs[name])
            if rgb.dtype != np.uint8 or rgb.shape != ref.shape:
                raise ValueError(f"Invalid simulated RGB sample {step} for {name}")
            delta = rgb.astype(np.int32) - ref
            self.rows.append((step, name, int(abs(delta).sum()), int((delta**2).sum())))
            for folder, frame in (("reference", ref), ("candidate", rgb)):
                Image.fromarray(frame).save(self.out / folder / f"{name}_{step}.png", compress_level=1)

    def finish(self):
        if not self.frames or self.frames[0] != 0 or self.frames[-1] != self.next-1:
            raise ValueError("Missing first or last paired observation")
        while self.next < self.n:
            self._read()
        for name, cap in self.readers.items():
            if cap.read()[0]:
                raise ValueError(f"Extra decoded frames for {name}")
        with (self.out / "rgb.csv").open("x", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["step", "camera", "absolute_error_sum", "squared_error_sum"])
            writer.writerows(self.rows)

        def score(rows):
            channels = len(rows)*480*640*3
            return dict(pairs=len(rows), mae_255=sum(r[2] for r in rows)/channels,
                        mse=sum(r[3] for r in rows)/channels)

        return dict(every=self.every, frames=self.frames, overall=score(self.rows),
                    cameras={name: score([r for r in self.rows if r[1] == name]) for name in self.readers})
