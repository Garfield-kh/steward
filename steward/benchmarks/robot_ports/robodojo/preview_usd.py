"""Capture independent layout-zero RGB-D observations and cold/warm timings."""
import argparse
import json
from pathlib import Path
import time

from PIL import Image
import numpy as np

from dojo_tasks import CONFIGS
from port import Rig, Port, layout_file
from usd_scene import UsdCpu


def preview(assets, task, out, wrists):
    rig = Rig("robodojo-arx-x5")
    path = layout_file(assets, task, 0, 0)
    start = time.perf_counter()
    backend = UsdCpu(rig.profile, assets, task, path)
    folder = out / task
    folder.mkdir(parents=True, exist_ok=True)
    port = Port(backend, rig.profile, folder, task, 0, 0)
    data = dict(load=time.perf_counter()-start, triangles=len(backend.view.faces), seconds={},
                textured=sum(m.texture is not None for m in backend.view.meshes.values()))
    for camera in port.camera_ids if wrists else ["cam_head"]:
        start = time.perf_counter()
        rgb, depth = port.frame(camera)
        data["seconds"][camera] = time.perf_counter()-start
        if (depth.shape != (480, 640) or rgb.shape != (480, 640, 3) or
                depth.dtype != np.uint16 or not depth.any() or rgb.std() < 2):
            raise RuntimeError(f"Invalid observation for {task}/{camera}")
        Image.fromarray(rgb).save(out / (task + ("" if camera == "cam_head" else "_"+camera)+".png"))
        Image.fromarray(depth).save(folder / (camera+"_mm.png"))
    port.command({"joints": {"L_joint1": .01}})
    data["steps"] = backend.steps
    (out / (task+".json")).write_text(json.dumps(data))
    print(task, data, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=CONFIGS)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wrists", action="store_true")
    args = parser.parse_args()
    preview(args.assets, args.task, args.out, args.wrists)
