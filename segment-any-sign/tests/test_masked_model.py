"""The model with padding masked, `experiments/masked_model.py`, on a batch without padding.

`enable_masking` makes padding invisible to upstream's `PoseTaggingModel`, and its
docstring says that a batch with no padding takes upstream's code paths unchanged.
This pins it on a small model with seeded weights: with masking on, both heads
give exactly what upstream's forward gives.

    cd segment-any-sign && pytest tests/test_masked_model.py
"""

import pytest

from tests.test_locations import UPSTREAM, needs

#: a model small enough to build in a test, whose transformer takes chunks of 16 frames
SMALL = {"pose_dims": (50, 3), "hidden_dim": 64, "encoder_depth": 1, "attn_nhead": 4,
         "num_frames": 16}


@needs(*UPSTREAM)
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("batch, frames", [(2, 16), (1, 32)])
def test_an_unpadded_batch_takes_upstreams_path(batch, frames, training):
    """Two sequences of one chunk, and one sequence of two chunks, each at its full length.

    In training mode BatchNorm uses the statistics of the batch; attention dropout is
    0, so neither forward draws anything at random.
    """
    import copy

    import torch
    from experiments.masked_model import enable_masking

    from sign_language_segmentation.model.model import PoseTaggingModel

    torch.manual_seed(0)
    upstream = PoseTaggingModel(**SMALL, attn_dropout=0.0)
    masked = enable_masking(copy.deepcopy(upstream))
    upstream.train(training)
    masked.train(training)
    pose = torch.randn(batch, frames, 50, 3)
    timestamps = (torch.arange(frames, dtype=torch.float32) / 25).expand(batch, -1)

    expected = upstream(pose, timestamps=timestamps)
    got = masked(pose, timestamps=timestamps, lengths=torch.full((batch,), frames))
    for level in ("sign", "sentence"):
        assert torch.equal(got[level], expected[level]), level
