"""The shared base of our dataset adapters, `experiments/dataset_adapter.py`.

An adapter written here over upstream's `example.pose`, with spans written by hand:
it gives upstream's item, and the labels of a level its corpus does not annotate are
all UNK.

    cd segment-any-sign && pytest tests/test_dataset_adapter.py
"""

from tests.test_locations import EXAMPLE_POSE, UPSTREAM, example_pose_header, needs


def example_adapter(levels):
    """An adapter of one validation item, the example pose, whose corpus annotates `levels`."""
    from experiments.dataset_adapter import ProjectDataset

    from sign_language_segmentation.datasets.common import Split

    fps, frames = example_pose_header()

    class Example(ProjectDataset):
        def __init__(self):
            self.split, self.num_frames, self.velocity, self.fps_aug = Split.DEV, 1024, False, False
            self.frame_dropout = self.body_part_dropout = 0.0
            self.items = [{"id": "example", "pose_path": str(EXAMPLE_POSE), "fps": fps,
                           "total_frames": frames,
                           "glosses": [{"start": 100.0, "end": 400.0}],
                           "sentences": [{"start": 50.0, "end": 900.0}]}]

        @classmethod
        def from_args(cls, split, args, **augment_kwargs):
            return cls()

    Example.levels = levels
    return Example()


@needs(*UPSTREAM)
def test_a_level_the_corpus_does_not_annotate_is_unk_and_the_rest_is_upstreams():
    import torch

    from sign_language_segmentation.datasets.common import BaseSegmentationDataset
    from sign_language_segmentation.utils.bio import BIO

    adapter = example_adapter(("sign",))
    datum = adapter[0]
    upstream = BaseSegmentationDataset.__getitem__(adapter, 0)

    assert torch.equal(datum["pose"], upstream["pose"])
    assert torch.equal(datum["timestamps"], upstream["timestamps"])
    assert torch.equal(datum["bio"]["sign"], upstream["bio"]["sign"])
    assert (datum["bio"]["sign"] != BIO["UNK"]).all()
    # the phrase span was given, and upstream labels it; the corpus does not annotate it
    assert (upstream["bio"]["sentence"] == BIO["I"]).any()
    assert (datum["bio"]["sentence"] == BIO["UNK"]).all()


@needs(*UPSTREAM)
def test_a_corpus_of_both_levels_gives_upstreams_item_unchanged():
    import torch

    from sign_language_segmentation.datasets.common import BaseSegmentationDataset

    adapter = example_adapter(("sign", "sentence"))
    datum, upstream = adapter[0], BaseSegmentationDataset.__getitem__(adapter, 0)
    for level in ("sign", "sentence"):
        assert torch.equal(datum["bio"][level], upstream["bio"][level])
