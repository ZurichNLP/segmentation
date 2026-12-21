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
