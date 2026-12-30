"""The two functions that score a clip, `frame_scores` and `segment_scores` of `metrics`.

Every scorer of the project calls them; each must give what the metric functions it
gathers give, called one by one. On labels and segments written by hand.

    cd segment-any-sign && pytest tests/test_clip_scores.py
"""

import numpy as np
import pytest

#: one clip of 12 frames in our ids (O 0, B 1, I 2), O absent from no class set
GOLD_BIO = np.array([0, 1, 2, 2, 0, 0, 1, 2, 2, 2, 0, 0])
PRED_BIO = np.array([0, 2, 2, 2, 0, 1, 2, 1, 2, 0, 0, 1])
#: three predicted segments against two gold ones, so that `%` is not its inverse
PRED = [{"start": 1, "end": 3}, {"start": 5, "end": 6}, {"start": 7, "end": 9}]
GOLD = [{"start": 1, "end": 3}, {"start": 6, "end": 9}]


@pytest.mark.parametrize("labels", [None, (0, 1, 2)])
def test_frame_scores_are_the_two_frame_f1(labels):
    from metrics import frame_f1, frame_f1_micro, frame_scores

    assert frame_scores(PRED_BIO, GOLD_BIO, labels=labels) == {
        "frame_f1": frame_f1(PRED_BIO, GOLD_BIO, labels=labels),
        "frame_f1_micro": frame_f1_micro(PRED_BIO, GOLD_BIO, labels=labels)}


def test_segment_scores_are_iou_percentage_and_the_counts():
    from metrics import global_iou, segment_counts, segment_percentage, segment_scores

    scores = segment_scores(PRED, GOLD, 12)
    assert set(scores) == {"iou", "percentage", "mf1s_counts"}
    assert scores["iou"] == global_iou(PRED, GOLD, 12)
    assert scores["percentage"] == segment_percentage(PRED, GOLD) == 1.5
    assert np.array_equal(scores["mf1s_counts"], segment_counts(PRED, GOLD))
