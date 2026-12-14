#!/usr/bin/env python3
"""Compose 3-column side-by-side H.264 showcase videos for GitHub PRs:
Left: Real Robot Video | Middle: DSH 2.0 Real2Sim | Right: DSH 0-GT Pure-Vision Control.
"""
import argparse
import subprocess


def get_duration(path: str) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ]).decode().strip()
    return float(out)


def build_3col_video(
    real_mp4: str,
    r2s_mp4: str,
    ctrl_mp4: str,
    out_mp4: str,
    scene_label: str,
    ctrl_status: str = "PASS",
    fps: int = 20,
    crf: int = 23,
) -> None:
    d1, d2, d3 = get_duration(real_mp4), get_duration(r2s_mp4), get_duration(ctrl_mp4)
    target = max(d1, d2, d3, 8.0)
    ctrl_color = "0x4ade80" if ctrl_status.upper() == "PASS" else "0xfbbf24"

    fc = (
        f"[0:v]fps={fps},scale=480:360:force_original_aspect_ratio=decrease,"
        f"pad=480:360:(ow-iw)/2:(oh-ih)/2:color=0x10131a,pad=480:400:0:40:color=0x0f172a,"
        f"drawtext=text='1. Real Robot Video ({scene_label})':fontcolor=0xe2e8f0:fontsize=18:x=(w-text_w)/2:y=11,"
        f"tpad=stop_mode=clone:stop_duration={max(0.0, target - d1):.2f}[v0];"
        f"[1:v]fps={fps},scale=480:360:force_original_aspect_ratio=decrease,"
        f"pad=480:360:(ow-iw)/2:(oh-ih)/2:color=0x10131a,pad=480:400:0:40:color=0x0f172a,"
        f"drawtext=text='2. DSH 2.0 Real2Sim (NPU-13, 0-Leak)':fontcolor=0x38bdf8:fontsize=18:x=(w-text_w)/2:y=11,"
        f"tpad=stop_mode=clone:stop_duration={max(0.0, target - d2):.2f}[v1];"
        f"[2:v]fps={fps},scale=480:360:force_original_aspect_ratio=decrease,"
        f"pad=480:360:(ow-iw)/2:(oh-ih)/2:color=0x10131a,pad=480:400:0:40:color=0x0f172a,"
        f"drawtext=text='3. DSH 0-GT Pure-Vision Control ({ctrl_status})':fontcolor={ctrl_color}:fontsize=18:x=(w-text_w)/2:y=11,"
        f"tpad=stop_mode=clone:stop_duration={max(0.0, target - d3):.2f}[v2];"
        f"[v0][v1][v2]hstack=inputs=3,trim=duration={target:.2f}[v]"
    )

    subprocess.check_call([
        "ffmpeg", "-y", "-i", real_mp4, "-i", r2s_mp4, "-i", ctrl_mp4,
        "-filter_complex", fc, "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-movflags", "+faststart", out_mp4,
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--r2s", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--status", default="PASS")
    args = ap.parse_args()
    build_3col_video(args.real, args.r2s, args.ctrl, args.out, args.scene, args.status)
