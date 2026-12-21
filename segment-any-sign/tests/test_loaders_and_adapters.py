"""What every loader of `datasets/` and every adapter of `experiments/` share.

One split vocabulary, `train`, `validation` and `test`: each loader takes the names of
the splits its corpus has and refuses any other, and the adapters give the loaders
upstream's splits (`train`, `dev`, `test`) through one table, `LOADER_SPLITS`.

    cd segment-any-sign && pytest tests/test_loaders_and_adapters.py
"""

import pytest

# `youtube`, a corpus of three videos written by hand, and the paths file pointing at it
from tests.test_locations import UPSTREAM, needs, youtube


@needs("pose_format")
@pytest.mark.usefixtures("youtube")
@pytest.mark.parametrize("split", ["test", "dev"])
def test_the_youtube_loader_refuses_a_split_it_does_not_have(split):
    from datasets.youtube_sl25 import load as yt

    with pytest.raises(ValueError, match=f"not '{split}'"):
        next(yt.clip_specs(split))


@needs(*UPSTREAM)
@pytest.mark.usefixtures("youtube")
def test_the_youtube_adapter_refuses_the_test_split():
    """It used to read any split but validation as the training videos."""
    from experiments.youtube_dataset import YouTube25Dataset

    from sign_language_segmentation.datasets.common import Split

    with pytest.raises(ValueError, match="not 'test'"):
        YouTube25Dataset(split=Split.TEST)


def test_the_dgs_loader_refuses_dev():
    from datasets.public_dgs_corpus import load as dgs_data

    with pytest.raises(ValueError, match="unknown split 'dev'"):
        next(dgs_data.clip_specs_native("dev"))
