"""The benchmark datasets of `datasets.BENCHMARK`, as the prediction scripts read them.

Run from `segment-any-sign/`:
    pytest tests/test_benchmark_datasets.py

A clip and a model written by hand stand for the data and the checkpoint: no test reads
data.
"""

import importlib
import json
import sys
import types

import pytest

from tests.project_files import ROOT
from tests.test_decoder_use import PREDICTED_IDS, one_hot_log_probs
from tests.test_locations import UPSTREAM, needs

#: A SignSuisse clip at a rate that is not a whole number. At 289/12 fps frame k is at
#: k * 12000 / 289 ms: 0, 41.5, 83.0, 124.6, 166.1, 207.6, 249.1, ... The span ends at
#: 208 ms, after frame 5; at the 24 fps that the pose header says, frame 5 is at
#: 208.3 ms, after the span.
CLIP = {"id": "114912", "pose": None, "fps": "289/12",
        "spans": {"sign": [{"start_time": 0.04, "end_time": 0.208}], "phrase": []},
        "group": {"annotator": "JV"}}


def predict_signsuisse(monkeypatch, tmp_path, *options) -> tuple[dict, list]:
    """`predict_2026.py --dataset signsuisse` on CLIP, with a model written by hand.

    Returns the prediction file and the rates the model's frame times were made at.
    """
    import argparse

    import numpy as np
    from benchmark import predict_2026 as predict
    from datasets.signsuisse import load as signsuisse

    class ModelByHand:
        stored_decode = None
        hparams = argparse.Namespace(num_frames=1024, pose_dims=(50, 3))

        def __call__(self, pose, timestamps=None):
            return {"sign": one_hot_log_probs(PREDICTED_IDS),
                    "sentence": one_hot_log_probs(PREDICTED_IDS)}

    rates = []

    def prepare(pose, fps, velocity=True):
        rates.append(fps)
        frames = len(PREDICTED_IDS)
        return np.zeros((frames, 50, 3), dtype=np.float32), np.arange(frames, dtype=np.float32) / fps

    monkeypatch.setattr(predict, "load_checkpoint", lambda path, device="cpu": ModelByHand())
    monkeypatch.setattr(predict, "prepare", prepare)
    monkeypatch.setattr(signsuisse, "benchmark_clips", lambda split: iter([CLIP]))
    out = tmp_path / "prediction.json"
    monkeypatch.setattr(sys, "argv", ["predict_2026.py", "--dataset", "signsuisse", "--split",
                                      "validation", "--model", str(tmp_path / "best.ckpt"),
                                      "--out", str(out), *options])
    predict.main()
    return json.loads(out.read_text()), rates


@needs(*UPSTREAM)
def test_a_clip_is_predicted_at_its_exact_rate_and_keeps_it_and_its_group(monkeypatch, tmp_path):
    from benchmark.score import score_clip

    payload, rates = predict_signsuisse(monkeypatch, tmp_path)
    assert rates == [289 / 12]
    assert (payload["dataset"], payload["source"], payload["phrase_gold"]) == ("signsuisse", None, None)
    [record] = payload["clips"]
    assert record["fps"] == "289/12"
    assert record["group"] == {"annotator": "JV"}
    assert record["gold_ms"] == {"sign": [{"start": 40, "end": 208}], "phrase": []}
    # the frames whose instants lie in the span, at the exact rate: 1 to 5
    assert record["gold"] == {"sign": [{"start": 1, "end": 5}], "phrase": []}
    assert record["gold_bio"] == {"sign": [[0, 1], [1, 1], [2, 4], [0, 3]], "phrase": [[0, 9]]}
    # score.py reads the rate as the file keeps it
    assert score_clip(record, "sign")["iou"] > 0


@needs(*UPSTREAM)
@pytest.mark.parametrize("option", [["--source", "native"], ["--fps", "25"], ["--phrase", "glosses"]])
def test_the_options_of_the_dgs_clips_are_refused_with_another_dataset(option, monkeypatch, tmp_path,
                                                                       capsys):
    with pytest.raises(SystemExit):
        predict_signsuisse(monkeypatch, tmp_path, *option)
    assert f"{option[0]}: only for --dataset dgs_corpus, not for signsuisse" in capsys.readouterr().err


def test_the_2023_script_refuses_a_clip_with_phrase_spans():
    # v2023's PoseSegmentsDataset would make one phrase of the clip's signs, not the
    # annotated phrase; the refusal comes before the vendored code is imported
    from benchmark.predict_2023 import v2023_datum

    with pytest.raises(ValueError, match="clip 114912 has phrase spans"):
        v2023_datum({**CLIP, "spans": {**CLIP["spans"], "phrase": CLIP["spans"]["sign"]}})


@needs(*UPSTREAM)
def test_a_dataset_with_an_adapter_is_registered_under_its_benchmark_name():
    """The adapter of a benchmark dataset is registered under its name in `BENCHMARK`.

    The adapters are the modules of `experiments/` that call `register_dataset`. An
    adapter reads a benchmark dataset when its module holds that dataset's loader,
    `datasets.<folder>.load`.
    """
    from datasets import BENCHMARK

    from sign_language_segmentation.datasets.common import DATASET_REGISTRY

    for path in sorted((ROOT / "experiments").glob("*.py")):
        if "register_dataset(" in path.read_text():
            importlib.import_module(f"experiments.{path.stem}")
    name_of = {folder: name for name, folder in BENCHMARK.items()}
    checked = []
    for registered, adapter in DATASET_REGISTRY.items():
        for value in vars(sys.modules[adapter.__module__]).values():
            if isinstance(value, types.ModuleType) and value.__name__.startswith("datasets."):
                folder = value.__name__.split(".")[1]
                if folder in name_of:
                    assert registered == name_of[folder], (adapter, folder)
                    checked.append(registered)
    assert "dgs_corpus" in checked
