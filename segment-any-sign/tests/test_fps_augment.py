"""Training windows of `experiments/fps_augment.py` where no trick applies.

`load_window` builds a training window under our frame-rate resampling, tempo
stretch or frame dropout, in place of upstream's `load_and_augment`. Where none of
them applies, its window must be upstream's un-augmented one: the same poses,
times and labels, from the same seeded draw. Upstream's window is labelled with
upstream's `create_bio`, which `train.py` replaces for a run, so each test starts
`main()` as the tests of the record of a run do, and compares under the rule a run
installs. The windows are cut from upstream's example pose, 130 frames at 30 fps.

    cd segment-any-sign && pytest tests/test_fps_augment.py
"""

import pytest

# `project`, the fixture of the working directory, for the tests of `main()`
from tests.test_decoder_use import project
from tests.test_locations import EXAMPLE_POSE, UPSTREAM, example_pose_header, needs
from tests.test_train_outputs import start_training

#: spans in milliseconds, written by hand: touching signs, bounds between frames
SIGNS = [{"start": 100.0, "end": 400.0}, {"start": 400.0, "end": 950.0},
         {"start": 2010.0, "end": 3501.0}]
SENTENCES = [{"start": 50.0, "end": 1900.0}, {"start": 2000.0, "end": 4300.0}]


def window(velocity: bool, num_frames: int) -> dict:
    """The arguments `load_window` and `load_and_augment` share, without any trick."""
    from sign_language_segmentation.datasets.common import Split

    fps, frames = example_pose_header()
    return {"pose_path": str(EXAMPLE_POSE), "fps": fps, "total_frames": frames,
            "signs": SIGNS, "sentences": SENTENCES, "split": Split.TRAIN,
            "num_frames": num_frames, "velocity": velocity, "frame_dropout": 0.0,
            "body_part_dropout": 0.0}


def assert_same(ours: dict, upstream: dict) -> None:
    import torch

    for key in ("pose", "timestamps"):
        assert ours[key].dtype == upstream[key].dtype, key
        assert torch.equal(ours[key], upstream[key]), key
    for level in ("sign", "sentence"):
        assert torch.equal(ours["bio"][level], upstream["bio"][level]), level
    # the spans reach the window: the labels are not all O
    assert (upstream["bio"]["sign"] > 1).any()


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
@pytest.mark.parametrize("velocity", [False, True])
def test_a_window_without_resampling_is_upstreams(velocity, monkeypatch):
    """`resample=False`, no dropout and no tempo: upstream's window from a random start.

    67 of the 130 frames leave 64 starts, drawn with `random.randint` by both.
    """
    import random

    from experiments.fps_augment import load_window

    from sign_language_segmentation.datasets.common import load_and_augment

    start_training(monkeypatch)
    arguments = window(velocity, num_frames=67)
    for seed in (0, 1, 2):
        random.seed(seed)
        ours = load_window(**arguments, resample=False)
        random.seed(seed)
        upstream = load_and_augment(**arguments, fps_aug=False)
        assert_same(ours, upstream)


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
@pytest.mark.parametrize("velocity", [False, True])
@pytest.mark.parametrize("tile", [0, 1])
def test_a_window_at_the_native_rate_on_whole_tiles_is_upstreams(tile, velocity, monkeypatch):
    """The claim of the module docstring: at the native rate, on a video of whole tiles.

    The drawn rate is the video's own, 30 fps, and the 130 frames are two tiles of 65.
    The window of the drawn tile is upstream's window that starts at that tile.
    """
    import types

    from experiments import fps_augment

    from sign_language_segmentation.datasets import common

    start_training(monkeypatch)
    fps, _ = example_pose_header()
    monkeypatch.setattr(fps_augment, "draw_rate", lambda rng: fps)
    arguments = window(velocity, num_frames=65)

    ours = fps_augment.load_window(**arguments, resample=True,
                                   rng=types.SimpleNamespace(randrange=lambda tiles: tile))

    def start(low, high):
        assert (low, high) == (0, 65)
        return tile * 65

    monkeypatch.setattr(common, "random", types.SimpleNamespace(randint=start))
    upstream = common.load_and_augment(**arguments, fps_aug=False)
    assert_same(ours, upstream)
