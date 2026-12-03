"""The gold spans of a prediction file in whole milliseconds (`gold_ms`).

`load.whole_ms`, which writes them; every committed prediction file, whose gold in
frames they must give; and a perfect model scored in time on the validation gold.

Run from `segment-any-sign/`:
    pytest tests/test_gold_times.py
"""

import json
import math
from fractions import Fraction

import numpy as np
import pytest
from datasets.public_dgs_corpus.load import whole_ms
from metrics import global_iou, mf1s_from_counts, on_time_grid, segment_counts, segment_percentage

from tests.project_files import ROOT
from tests.test_locations import UPSTREAM, needs

PREDICTIONS = sorted((ROOT / "experiments" / "predictions").glob("*.json"))
WITH_THRESHOLDS = [p for p in PREDICTIONS if json.loads(p.read_text()).get("thresholds")]


def span(start: float, end: float) -> dict:
    return {"start_time": start, "end_time": end}


def test_whole_ms_gives_back_the_milliseconds_of_the_annotation():
    # load.py makes the seconds as the ELAN milliseconds divided by 1000
    starts = (0, 20, 1001, 964460, 3599980)
    spans = [span(ms / 1000, (ms + 380) / 1000) for ms in starts]
    assert whole_ms(spans) == [{"start": ms, "end": ms + 380} for ms in starts]


def test_whole_ms_keeps_the_order_and_a_span_annotated_twice():
    spans = [span(0.1, 0.2), span(0.04, 0.08), span(0.1, 0.2)]
    assert whole_ms(spans) == [{"start": 100, "end": 200}, {"start": 40, "end": 80},
                               {"start": 100, "end": 200}]


@pytest.mark.parametrize("seconds", [0.0415, 1 / 24, 0.1 + 0.2])
def test_whole_ms_refuses_a_bound_that_is_not_a_whole_millisecond(seconds):
    with pytest.raises(ValueError, match="whole number of milliseconds"):
        whole_ms([span(0.0, seconds)])


# --- every committed prediction file ------------------------------------------

def seconds(spans: list[dict]) -> list[dict]:
    """Spans in ms as the loaders give them, in seconds."""
    return [{"start_time": s["start"] / 1000, "end_time": s["end"] / 1000} for s in spans]


@needs(*UPSTREAM)
@pytest.mark.parametrize("path", [p for p in PREDICTIONS if p not in WITH_THRESHOLDS],
                         ids=lambda path: path.stem)
def test_gold_ms_gives_the_gold_in_frames_of_a_file_of_predict_dgs_2026(path):
    import torch
    from benchmark.predict_dgs_2026 import BIO_2026_TO_OURS, rle

    from sign_language_segmentation.metrics import bio_labels_to_segments
    from sign_language_segmentation.utils.bio import create_bio_from_times

    for clip in json.loads(path.read_text())["clips"]:
        # the frame times of predict_dgs_2026.prepare, in ms
        frame_times_ms = (np.arange(clip["num_frames"], dtype=np.float32) / clip["fps"]) * 1000
        for level, spans in clip["gold_ms"].items():
            # in ms as the script gives them: seconds times 1000
            bio = create_bio_from_times([{"start": s["start_time"] * 1000, "end": s["end_time"] * 1000}
                                         for s in seconds(spans)], frame_times_ms)
            assert rle([BIO_2026_TO_OURS[int(v)] for v in bio]) == clip["gold_bio"][level]
            assert bio_labels_to_segments(torch.from_numpy(bio.astype(np.int64))) == clip["gold"][level]


@pytest.mark.parametrize("path", WITH_THRESHOLDS, ids=lambda path: path.stem)
def test_gold_ms_gives_the_gold_segments_of_a_file_of_predict_dgs_2023(path):
    from benchmark.predict_dgs_2023 import to_frames

    for clip in json.loads(path.read_text())["clips"]:
        for level, spans in clip["gold_ms"].items():
            assert to_frames(seconds(spans), clip["fps"], clip["num_frames"]) == clip["gold"][level]


# --- a perfect model, in time, on the validation gold ---------------------------

def perfect_model(name: str) -> dict:
    """IoU, % and mF1S of a perfect model at the frame rate of a committed file.

    For each distinct gold span, the model predicts the frames whose instants lie in
    it; where two spans touch, both segments hold the frame they share, which no
    decoder gives. Scored as `score.py` scores a file: the clips with gold, IoU and %
    the mean over them, mF1S from the counts summed over them.
    """
    payload = json.loads((ROOT / "experiments" / "predictions" / f"{name}.json").read_text())
    scores = {}
    for level in ("sign", "phrase"):
        ious, percentages, counts = [], [], []
        for clip in payload["clips"]:
            if not clip["gold_ms"][level]:
                continue
            fps, last = Fraction(clip["fps"]), clip["num_frames"] - 1    # 50.0 or 25, exact
            spans = dict.fromkeys((s["start"], s["end"]) for s in clip["gold_ms"][level])
            frames = [{"start": min(math.ceil(start * fps / 1000), last),
                       "end": min(math.floor(end * fps / 1000), last)} for start, end in spans]
            pred, gold, length = on_time_grid([f for f in frames if f["start"] <= f["end"]], fps,
                                              clip["gold_ms"][level])
            ious.append(global_iou(pred, gold, length))
            percentages.append(segment_percentage(pred, gold))
            counts.append(segment_counts(pred, gold))
        scores[level] = (float(np.mean(ious)), float(np.mean(percentages)),
                         mf1s_from_counts(np.sum(counts, axis=0)))
    return scores


def test_a_perfect_model_at_50_fps_scores_exactly_one():
    assert perfect_model("2026_shipped") == {"sign": (1.0, 1.0, 1.0), "phrase": (1.0, 1.0, 1.0)}


def test_a_perfect_model_at_25_fps_misses_the_instants_between_its_frames():
    # what on_time_grid gives for this model on the validation gold: below 1, since the
    # gold bounds on the 20 ms grid that fall between its 40 ms instants have no frame
    assert perfect_model("2023_E1s_tuned") == {
        "sign": (0.9289053098584632, 1.0, 0.9271234712682191),
        "phrase": (0.9914985880734792, 1.0, 0.999741468459152)}
