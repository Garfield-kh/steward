"""MetaWorld body for the original Steward's planar arm (GridArm): the hand moves by translation only (mocap), so
the planar arm turns about the centre of the hand's box and reaches out to the largest circle inside that box,
at every lift the box allows, wrist angles 0 only (the hand never turns)."""
import base64
import json
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
p = json.load(open(src))
a = p["arms"][0]
lim = a["limits"]
home = a["home_tcp"]
dz = float(home["lift"]) - float(home["joints"]["mw_z"])  # TCP below the gantry carriage
x0, x1 = lim["mw_x"]
y0, y1 = lim["mw_y"]
z0, z1 = lim["mw_z"]
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
rmax = min(x1 - x0, y1 - y0) / 2
step = 0.02
reach = [0.0, round(rmax - rmax % step, 4), step]
lift = [0.0, round(z1 + dz + step, 4), step]
nr = int(round(reach[1] / step)) + 1
nl = int(round(lift[1] / step)) + 1
bm = np.zeros((1, 1, 1, nr, nl), bool)
for j in range(nl):
    h = j * step
    if z0 + dz <= h <= z1 + dz:
        bm[0, 0, 0, :, j] = True
a["envelope"] = {"grid": {"yaw": [0.0], "roll": [0.0], "pitch": [0.0], "lift": lift, "reach": reach},
                 "reachable": base64.b64encode(np.packbits(bm.ravel()).tobytes()).decode("ascii"),
                 "note": "translation-only hand: circle of radius %.3f m about the box centre (%.3f, %.3f), lifts %.3f..%.3f m"
                         % (rmax, cx, cy, z0 + dz, z1 + dz)}
a["tool_offset"], a["lateral"] = 0.0, 0.0
p["base"]["pivot"] = [round(cx, 4), round(cy, 4)]
json.dump(p, open(dst, "w"), indent=1)
print(dst, "pivot", p["base"]["pivot"], "rmax", rmax, "lifts", z0 + dz, z1 + dz, "cells", int(bm.sum()))
