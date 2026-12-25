"""Two functions of `benchmark/predict_2026.py` that every user of the 2026 model shares.

`takes_velocity`, whether a model takes velocity, and `gold_labels`, the gold labels of
a clip in its frames. `predict_2026.py`, `experiments/eval_youtube.py` and the figures
of `experiments/plot_segmentation.py` go through both, the first in `run_model`.

    cd segment-any-sign && pytest tests/test_predict_2026.py
"""

import json
from fractions import Fraction

import numpy as np
import pytest

from tests.test_gold_times import PREDICTIONS, WITH_THRESHOLDS, seconds
from tests.test_locations import UPSTREAM, needs


@pytest.mark.parametrize("hparams, expected", [({"pose_dims": (50, 3)}, False),
                                               ({"pose_dims": (50, 6)}, True),
                                               ({}, True)])          # the shipped model's
def test_takes_velocity_reads_the_values_per_joint(hparams, expected):
    import argparse
    import types

    from benchmark.predict_2026 import takes_velocity

    model = types.SimpleNamespace(hparams=argparse.Namespace(**hparams))
    assert takes_velocity(model) is expected


@needs(*UPSTREAM)
@pytest.mark.parametrize("path", [p for p in PREDICTIONS if p not in WITH_THRESHOLDS],
                         ids=lambda path: path.stem)
def test_gold_labels_are_the_gold_of_every_file_of_predict_2026(path):
    """From the gold of the file in seconds, on the frame times of `prepare`."""
    from benchmark.predict_2026 import BIO_2026_TO_OURS, gold_labels, rle

    for clip in json.loads(path.read_text())["clips"]:
        frame_times = np.arange(clip["num_frames"], dtype=np.float32) / float(Fraction(clip["fps"]))
        for level, spans in clip["gold_ms"].items():
            labels = gold_labels(seconds(spans), frame_times)
            assert rle([BIO_2026_TO_OURS[int(v)] for v in labels]) == clip["gold_bio"][level]
