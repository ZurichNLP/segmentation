"""The header of a .pose file, as `datasets/poses.py` reads it for the loaders.

    cd segment-any-sign && pytest tests/test_poses.py
"""

from tests.test_locations import EXAMPLE_POSE, example_pose_header, needs


@needs("pose_format")
def test_pose_meta_reads_the_rate_and_frame_count_of_the_header_and_keeps_them():
    from datasets.poses import pose_meta

    cache = {}
    assert pose_meta(str(EXAMPLE_POSE), cache) == example_pose_header()
    assert cache == {str(EXAMPLE_POSE): dict(zip(("fps", "total_frames"), example_pose_header()))}


def test_pose_meta_answers_from_the_cache_without_opening_the_file(tmp_path):
    from datasets.poses import pose_meta

    missing = str(tmp_path / "not_there.pose")
    assert pose_meta(missing, {missing: {"fps": 24.0, "total_frames": 7}}) == (24.0, 7)
