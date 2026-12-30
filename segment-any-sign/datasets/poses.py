"""A .pose file's frame rate and frame count, read from its header without decoding the body.

`pose_meta` gives them, which is what a training adapter needs up front: it reads its
windows itself. The loaders of the Public DGS Corpus (`public_dgs_corpus/load.py`,
`clip_specs_native`) and of YouTube-SL-25 (`youtube_sl25/load.py`, its header cache),
and the adapters of `experiments/`, for a clip whose loader gives no frame count
(`ProjectDataset`, `experiments/dataset_adapter.py`), read their pose files this way.
pose-format is imported inside the function, so that every environment can import this
module.
"""

from __future__ import annotations


def pose_meta(pose_path: str, cache: dict) -> tuple[float, int]:
    """fps and frame count from a .pose header, without decoding the body."""
    if pose_path in cache:
        return cache[pose_path]["fps"], cache[pose_path]["total_frames"]

    from pose_format import Pose
    from pose_format.pose_body import EmptyPoseBody

    with open(pose_path, "rb") as f:
        pose = Pose.read(f, pose_body=EmptyPoseBody)
    fps, total = float(pose.body.fps), len(pose.body.data)
    cache[pose_path] = {"fps": fps, "total_frames": total}
    return fps, total
