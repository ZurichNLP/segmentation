"""Our copy of upstream's loss, where nothing of ours applies.

`ValidationMetricsModel.step` (`experiments/validation_metrics.py`) does not call
upstream's `PoseTaggingModel.step`: it copies it, to supervise only the levels a run
trains and to pass the lengths of a batch to the forward. Where both levels are
supervised, no class weight is set and the batch has no padding, the copy must give
upstream's loss exactly, Dice term included.

    cd segment-any-sign && pytest tests/test_loss.py
"""

from tests.test_decoder_use import SMALL
from tests.test_locations import UPSTREAM, needs


@needs(*UPSTREAM)
def test_our_loss_is_upstreams_where_nothing_of_ours_applies(monkeypatch):
    """Two sequences of 16 frames, both levels, Dice weight 1.5, the same weights.

    The sign gold of the second sequence ends in four UNK frames, which both losses
    leave out.
    """
    import torch
    from experiments.validation_metrics import ValidationMetricsModel

    from sign_language_segmentation.model.model import PoseTaggingModel

    torch.manual_seed(0)
    upstream = PoseTaggingModel(**SMALL, dice_loss_weight=1.5).eval()
    ours = ValidationMetricsModel(**SMALL, dice_loss_weight=1.5).eval()
    ours.load_state_dict(upstream.state_dict())
    assert ours.levels == ("sign", "sentence") and ours.class_weights is None
    for model in (upstream, ours):
        monkeypatch.setattr(model, "log", lambda *arguments, **options: None)

    sign = torch.randint(1, 4, (2, 16))              # upstream's ids: O 1, B 2, I 3
    sign[1, -4:] = 0                                 # UNK
    batch = {"pose": torch.randn(2, 16, 50, 3),
             "timestamps": (torch.arange(16, dtype=torch.float32) / 25).expand(2, -1),
             "lengths": torch.tensor([16, 16]),
             "bio": {"sign": sign, "sentence": torch.randint(1, 4, (2, 16))}}

    assert torch.equal(ours.step(batch, name="train"), upstream.step(batch, name="train"))
