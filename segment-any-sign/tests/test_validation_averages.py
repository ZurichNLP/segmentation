"""Validation averages the values of its clips as `score.py` averages a table.

`ValidationMetricsModel._log_collected` logs, for each level, the mean over the clips of
frame F1 macro and micro, IoU and `%`, and the mF1S of the counts summed over the clips:
`aggregate` of `metrics`, which `score.py` uses. `_log_other_decoders` logs the IoU, `%`
and mF1S of each other decoder, averaged by `aggregate` too. The per-clip values here are
chosen so that their sum divided by their number is another double than their `np.mean`,
which sums in pairs.

    cd segment-any-sign && pytest tests/test_validation_averages.py
"""

import numpy as np

from tests.test_decoder_use import SMALL
from tests.test_locations import UPSTREAM, needs

#: ten per-clip values whose sum divided by ten is not their np.mean
VALUES = [(k + 1) * (1 / 3) % 1 for k in range(10)]


@needs(*UPSTREAM)
def test_validation_logs_the_averages_of_aggregate_bit_for_bit(monkeypatch):
    from experiments.validation_metrics import ValidationMetricsModel, _empty
    from metrics import aggregate

    assert sum(VALUES) / len(VALUES) != float(np.mean(VALUES))
    clips = [{"frame_f1": value, "frame_f1_micro": 1 - value, "iou": value,
              "percentage": 2 * value, "mf1s_counts": np.array([[k % 3, 1, 2]] * 8)}
             for k, value in enumerate(VALUES)]
    collected = _empty()
    for clip in clips:
        for key, value in clip.items():
            collected["sign"][key].append(value)
    model = ValidationMetricsModel(**SMALL)
    logged = {}
    monkeypatch.setattr(model, "log", lambda key, value, **options: logged.__setitem__(key, value))
    model._log_collected(collected, "validation")

    expected = aggregate(clips)
    for key in ("frame_f1", "frame_f1_micro", "iou", "percentage", "mf1s"):
        assert logged[f"validation_sign_{key}"] == expected[key], key


@needs(*UPSTREAM)
def test_validation_logs_the_averages_of_aggregate_for_the_other_decoders(monkeypatch):
    from experiments.validation_metrics import ValidationMetricsModel, _empty
    from metrics import aggregate

    clips = [{"iou": value, "percentage": 2 * value, "mf1s_counts": np.array([[k % 3, 1, 2]] * 8)}
             for k, value in enumerate(VALUES)]
    collected = _empty()
    collected["sign"]["others"]["b-ignoring"] = {key: [clip[key] for clip in clips]
                                                 for key in clips[0]}
    model = ValidationMetricsModel(**SMALL)
    logged = {}
    monkeypatch.setattr(model, "log", lambda key, value, **options: logged.__setitem__(key, value))
    model._log_other_decoders(collected, "validation")

    expected = aggregate(clips, keys=("iou", "percentage"))
    for key in ("iou", "percentage", "mf1s"):
        assert logged[f"decoders/validation_sign_{key}_b-ignoring"] == expected[key], key
