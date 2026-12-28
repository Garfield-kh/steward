"""Extract fixed X5 simulation traces from the RoboDojo Hybrid dataset.

Source: https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes
Use data/chunk-000/file-{episode:03d}.parquet at REVISION. Each task allowed
200 extra controls beyond the local limit. The recordings lack GPU solver evidence.
"""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np


REVISION = "5db2dcf5d8edd917cb9b1ed722e5a58da97751eb"
# Pinned case order follows the four layout indices in group 0.
RECORDS = json.loads(Path(__file__).with_name("hybrid-records.json").read_bytes())


def case(task, layout):
    """Select a pinned release entry without accepting negative or boolean indices."""
    if (task not in RECORDS or type(layout) is not int or not 0 <= layout < len(RECORDS[task])):
        raise ValueError("Expected a supported X5 task and standard layout index from 0 to 3")
    return RECORDS[task][layout]


def _extract(data, episode, n, task_id):
    steps = np.arange(n+1)
    if (not np.all(data["episode_index"] == episode) or not np.all(data["task_index"] == task_id)
            or not np.array_equal(data["frame_index"], steps)
            or not np.array_equal(data["observation.control_step"], steps)
            or not np.array_equal(data["observation.physics_step"], steps*10)
            or not np.allclose(data["observation.sim_time"], steps/25, rtol=0, atol=1e-9)
            or not np.array_equal(data["action.control_step"], np.r_[steps[1:], -1])
            or not np.array_equal(data["action.valid"], steps < n)
            or not np.array_equal(data["observation.native_complete"], steps == n)):
        raise ValueError("Unexpected episode, time sequence or terminal marker")
    actions = data["action"][:-1]
    states = data["observation.state"]
    rounded = data["observation.state_npz"].astype(np.float32)
    if (actions.shape != (n, 14) or states.shape != (n+1, 14)
            or not np.isfinite(actions).all() or not np.isfinite(states).all()
            or not np.isnan(data["action"][-1]).all()
            or np.any((actions[:, 6::7] < 0) | (actions[:, 6::7] > 1))
            or not np.allclose(states[0], ([0]*6+[1])*2, rtol=0, atol=1e-9)
            or not np.array_equal(rounded, states.astype(np.float32))):
        raise ValueError("Invalid X5 controls or observations")
    return dict(actions=actions, states=states, states_npz=rounded,
                action_steps=data["action.control_step"][:-1], control_steps=data["observation.control_step"],
                physics_steps=data["observation.physics_step"], sim_time=data["observation.sim_time"],
                success=data["observation.native_success"], complete=data["observation.native_complete"],
                action_source=data["action.source"][:-1], decision_index=data["action.decision_index"][:-1])


def load_hybrid(path, layout, task="stack_blocks"):
    """Return 14-D controls and observations. Action k takes states[k] to states[k+1].

    Pi_05 uses six joint angles and one normalized opening per arm, left first.
    The two reported openings are commands, not measured finger positions.
    """
    entry = case(task, layout)
    episode = entry["episode"]
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["parquet"]:
        raise ValueError(f"SHA-256 mismatch for layout {layout}, episode {episode} at {REVISION}")
    import pyarrow.parquet as pq

    table = pq.read_table(BytesIO(raw), use_threads=False)
    return _extract({name: np.asarray(col.to_pylist()) for name, col in zip(table.column_names, table.columns)},
                    episode, entry["steps"], entry["task_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--task", choices=RECORDS, default="stack_blocks")
    parser.add_argument("--layout", type=int, choices=range(4), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = load_hybrid(args.parquet, args.layout, args.task)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, **record)


if __name__ == "__main__":
    main()
