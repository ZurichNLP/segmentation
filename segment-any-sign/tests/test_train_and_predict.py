"""What training and prediction share must be the same on both sides.

A run trains and validates on the items of an adapter (`experiments/`); a prediction
file is written by `benchmark/predict_2026.py`. Both build the gold labels of a clip
from the same spans. The tests here run each side on the same clip, upstream's example
pose (130 frames at 30 fps) with gold written by hand, and require the same result.
Training labels are built under the rule `train.py` installs for a run, so the tests
that need them start `main()` as the tests of the record of a run do.

    cd segment-any-sign && pytest tests/test_train_and_predict.py
"""

import json
import sys

import pytest

from tests.test_dataset_adapter import example_adapter

# `project`, the fixture of the working directory, for the tests of `main()`
from tests.test_decoder_use import one_hot_log_probs, project
from tests.test_locations import EXAMPLE_POSE, UPSTREAM, example_pose_header, needs
from tests.test_train_outputs import start_training

#: the gold of the example pose, as the DGS loader gives a clip's sentences: two signs
#: that touch at 0.4 s, a frame instant, and bounds between two frames (0.95, 2.01 and
#: 3.501 s; frames are 1/30 s apart)
SENTENCES = [{"start_time": 0.05, "end_time": 1.9,
              "glosses": [{"start_time": 0.1, "end_time": 0.4},
                          {"start_time": 0.4, "end_time": 0.95}]},
             {"start_time": 2.0, "end_time": 4.3,
              "glosses": [{"start_time": 2.01, "end_time": 3.501}]}]


def predict_example(monkeypatch, tmp_path) -> dict:
    """`predict_2026.py` on the example pose as the one DGS validation clip; the file it writes.

    The model is written by hand: it takes 3 values per joint and predicts O everywhere.
    """
    import argparse

    from benchmark import predict_2026 as predict
    from pose_format import Pose

    class ModelByHand:
        stored_decode = None
        hparams = argparse.Namespace(num_frames=1024, pose_dims=(50, 3))

        def __call__(self, pose, timestamps=None):
            return {level: one_hot_log_probs([1] * pose.shape[1]) for level in ("sign", "sentence")}

    fps, _ = example_pose_header()
    clip = {"id": "example", "fps": fps, "pose": Pose.read(EXAMPLE_POSE.read_bytes()),
            "sentences": SENTENCES}
    monkeypatch.setattr(predict, "load_checkpoint", lambda path, device="cpu": ModelByHand())
    monkeypatch.setattr(predict.dgs_data, "iter_clips_native", lambda split: iter([clip]))
    out = tmp_path / "prediction.json"
    monkeypatch.setattr(sys, "argv", ["predict_2026.py", "--split", "validation", "--out", str(out),
                                      "--model", str(tmp_path / "best.ckpt")])
    predict.main()
    return json.loads(out.read_text())


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
def test_training_gold_is_the_gold_of_a_prediction_file(tmp_path, monkeypatch):
    """The labels validation gives a clip are the `gold_bio` of its prediction file.

    Validation reads an item of an adapter, whose spans are the loader's in
    milliseconds; the prediction script reads the loader's clip. Both levels.
    """
    from benchmark.predict_2026 import BIO_2026_TO_OURS, rle
    from datasets.public_dgs_corpus.load import sign_phrase_spans
    from experiments.dataset_adapter import to_ms

    start_training(monkeypatch)
    spans = sign_phrase_spans(SENTENCES, phrase="glosses")
    adapter = example_adapter(("sign", "sentence"), split="dev")
    adapter.items[0].update(glosses=to_ms(spans["sign"]), sentences=to_ms(spans["phrase"]))
    validation = adapter[0]["bio"]

    [clip] = predict_example(monkeypatch, tmp_path)["clips"]
    for upstream_level, level in (("sign", "sign"), ("sentence", "phrase")):
        ours = [BIO_2026_TO_OURS[label] for label in validation[upstream_level].tolist()]
        assert clip["gold_bio"][level] == rle(ours), level
    # the second sign starts at a frame instant, where the first ends: two segments
    assert clip["gold"]["sign"][:2] == [{"start": 3, "end": 11}, {"start": 12, "end": 28}]


#: one clip at 1000 fps, so that frame n is the instant n ms, in upstream's ids (O 1, B 2,
#: I 3); the gold spans do not touch, and each decoder makes other segments of the labels
#:   frame      0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
#:   gold       O O B I I I O O O B I  I  I  O  O  O  B  I  I  I  I  O  O  O    2-5, 9-12, 16-20
#:   predicted  O O I I I I O O B I B  I  I  I  O  O  O  B  I  I  O  O  B  O
GOLD = [1, 1, 2, 3, 3, 3, 1, 1, 1, 2, 3, 3, 3, 1, 1, 1, 2, 3, 3, 3, 3, 1, 1, 1]
PREDICTED = [1, 1, 3, 3, 3, 3, 1, 1, 2, 3, 2, 3, 3, 3, 1, 1, 1, 2, 3, 3, 1, 1, 2, 1]
GOLD_MS = [{"start": 2, "end": 5}, {"start": 9, "end": 12}, {"start": 16, "end": 20}]


@needs(*UPSTREAM)
@pytest.mark.parametrize("name", ["b-honouring", "b-ignoring", "i-runs-kept"])
def test_validation_in_frames_equals_score_in_time_where_frames_are_milliseconds(name,
                                                                                monkeypatch):
    """What validation logs for a clip is what `score.py` gives it, where frames are milliseconds.

    Validation scores in frames, against the gold of the labels; `score.py` scores IoU,
    `%` and mF1S in time, against the gold in milliseconds (`on_time_grid`). At 1000 fps
    the grid of time is the frames, so the two must agree: frame F1 macro and micro,
    IoU, `%` and mF1S, both levels, with each decoder as the decoder of the run.
    """
    import torch
    from benchmark.predict_2026 import BIO_2026_TO_OURS, rle
    from benchmark.score import score_clip
    from experiments.validation_metrics import ValidationMetricsModel, _empty
    from metrics import get_decoder

    from tests.test_decoder_use import SMALL

    monkeypatch.setattr(ValidationMetricsModel, "decoder", get_decoder(name))
    model = ValidationMetricsModel(**SMALL)
    logged = {}
    monkeypatch.setattr(model, "log", lambda key, value, **options: logged.__setitem__(key, value))
    gold, predicted = torch.tensor([GOLD]), one_hot_log_probs(PREDICTED)
    collected = _empty()
    model._accumulate({"pose": torch.zeros(1, len(GOLD), 50, 3),
                       "bio": {"sign": gold, "sentence": gold}},
                      collected, log_probs={"sign": predicted, "sentence": predicted})
    model._log_collected(collected, "validation")

    def ours(labels):
        return rle([BIO_2026_TO_OURS[label] for label in labels])

    clip = {"id": "by_hand", "fps": 1000, "gold_ms": {"sign": GOLD_MS, "phrase": GOLD_MS},
            "gold_bio": {"sign": ours(GOLD), "phrase": ours(GOLD)},
            "pred_bio": {"sign": ours(PREDICTED), "phrase": ours(PREDICTED)}}
    for level in ("sign", "phrase"):
        expected = score_clip(clip, level, get_decoder(name))
        for key in ("frame_f1", "frame_f1_micro", "iou", "percentage", "mf1s"):
            assert logged[f"validation_{level}_{key}"] == expected[key], (level, key)


@needs(*UPSTREAM)
@pytest.mark.parametrize("velocity", [False, True])
def test_the_input_of_training_is_the_input_of_inference(velocity):
    """A validation item's pose and times are what `predict_2026.prepare` gives a model.

    The item is upstream's, read through an adapter with `fps_aug` off, as at
    validation; `prepare` is the input of every prediction script. Values and dtype.
    """
    import numpy as np
    from benchmark.predict_2026 import prepare
    from pose_format import Pose

    adapter = example_adapter(("sign", "sentence"), split="dev")
    adapter.velocity = velocity
    item = adapter[0]
    fps, _ = example_pose_header()
    pose, times = prepare(Pose.read(EXAMPLE_POSE.read_bytes()), fps, velocity=velocity)

    assert pose.shape[-1] == (6 if velocity else 3)
    for training, inference in ((item["pose"].numpy(), pose), (item["timestamps"].numpy(), times)):
        assert training.dtype == inference.dtype
        assert np.array_equal(training, inference)
