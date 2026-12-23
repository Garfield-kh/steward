"""Replay one public Explorer program on one recorded RGB-D packet in the isolated CPU worker."""

from pathlib import Path
from research_diagnostic import diagnose

# The archived Python is passed to the same sandbox broker used by a live episode.
# Use a fresh cell and bypass only the physical camera. No robot state or execution.
_DRIVER = """
from pathlib import Path
from types import SimpleNamespace
import json, hashlib
import numpy as np
from research_cells import install_client
install_client('/cells.sock')
import steward.ego.perception_python as pp

folders = next(Path('evidence').iterdir())/'frames'
source = CUSTOM or (folders / str(PROGRAM_CELL) / 'program.py').read_text()
with np.load(folders / str(PACKET_CELL) / 'f0.npz', allow_pickle=False) as packet:
    frame = {k:packet[k] for k in packet.files}
pp.public_frame = lambda runtime, camera, sam: ('cpu-replay',frame)
session = pp.PythonPerception(SimpleNamespace(out_dir=None,segmenter=object()))
reply = session.run(dict(source=source,sam='sam_mask' in frame))
print(json.dumps(dict(cell_ok=reply.get('ok'),error=reply.get('error','').splitlines()[-3:],
                      result=reply.get('result'),input_fields=sorted(frame),
                      program_sha256=hashlib.sha256(source.encode()).hexdigest()),
                 ensure_ascii=False,allow_nan=False))
"""


def replay(root: Path, source: Path, q: dict):
    frames = q.get("frames")
    if (
        not q.get("tag")
        or type(frames) is not list
        or len(frames) not in (1, 2)
        or not all(type(n) is int and n > 0 for n in frames)
    ):
        raise ValueError("Choose [program_cell] or [program_cell, packet_cell]")
    custom = q.get("probe", "")
    if type(custom) is not str or len(custom.encode()) > 16000 or (custom and len(frames) != 1):
        raise ValueError("Use one packet and at most 16KB for a counterexample cell")
    code = f"PROGRAM_CELL={frames[0]}\nPACKET_CELL={frames[-1]}\nCUSTOM={custom!r}\n" + _DRIVER
    return diagnose(
        root,
        source,
        dict(tag=q["tag"], frames=list(dict.fromkeys(frames)), robot=q.get("robot", {}), program=code),
        replay=True,
    )
