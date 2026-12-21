"""The checkpoints of a run folder, oldest first (`checkpoints` of experiments/checkpoints.py).

    cd segment-any-sign && pytest tests/test_newest_checkpoint.py
"""

import os

from tests.test_locations import UPSTREAM, needs


@needs(*UPSTREAM)
def test_the_checkpoints_of_a_run_are_ordered_by_time_not_by_name(tmp_path):
    """`best-v1.ckpt` sorts before `best.ckpt` by name; here it is the newer of the two."""
    from experiments.checkpoints import checkpoints, newest_checkpoint

    for age, name in ((300, "best.ckpt"), (200, "best-v1.ckpt"), (100, "last.ckpt")):
        (tmp_path / name).write_bytes(b"")
        os.utime(tmp_path / name, (1_000_000 - age, 1_000_000 - age))

    assert checkpoints(tmp_path) == [tmp_path / "best.ckpt", tmp_path / "best-v1.ckpt"]
    assert checkpoints(tmp_path, "last") == [tmp_path / "last.ckpt"]
    assert newest_checkpoint(tmp_path) == tmp_path / "best-v1.ckpt"
