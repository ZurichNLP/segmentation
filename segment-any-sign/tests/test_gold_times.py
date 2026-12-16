"""The gold spans of a prediction file in whole milliseconds (`gold_ms`).

`metrics.whole_ms`, which writes them; every committed prediction file, whose gold in
frames they must give, and for a file of the 2023 script its frame labels; a SignSuisse
file, which has no phrase gold; and a perfect model scored in time on the validation gold.

Run from `segment-any-sign/`:
    pytest tests/test_gold_times.py
"""

import json
import math
from fractions import Fraction

import numpy as np
import pytest
from benchmark.score import score_clip, selected
from metrics import aggregate, whole_ms

from tests.project_files import ROOT
from tests.test_locations import UPSTREAM, needs

PREDICTIONS = sorted((ROOT / "experiments" / "predictions").glob("*.json"))
WITH_THRESHOLDS = [p for p in PREDICTIONS if json.loads(p.read_text()).get("thresholds")]
SIGNSUISSE = [p for p in PREDICTIONS if json.loads(p.read_text())["dataset"] == "signsuisse"]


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
def test_gold_ms_gives_the_gold_in_frames_of_a_file_of_predict_2026(path):
    import torch
    from benchmark.predict_2026 import BIO_2026_TO_OURS, rle

    from sign_language_segmentation.metrics import bio_labels_to_segments
    from sign_language_segmentation.utils.bio import create_bio_from_times

    for clip in json.loads(path.read_text())["clips"]:
        # the frame times of predict_2026.prepare, in ms
        frame_times_ms = (np.arange(clip["num_frames"], dtype=np.float32) / float(Fraction(clip["fps"]))) * 1000
        for level, spans in clip["gold_ms"].items():
            # in ms as the script gives them: seconds times 1000
            bio = create_bio_from_times([{"start": s["start_time"] * 1000, "end": s["end_time"] * 1000}
                                         for s in seconds(spans)], frame_times_ms)
            assert rle([BIO_2026_TO_OURS[int(v)] for v in bio]) == clip["gold_bio"][level]
            assert bio_labels_to_segments(torch.from_numpy(bio.astype(np.int64))) == clip["gold"][level]


@pytest.mark.parametrize("path", WITH_THRESHOLDS, ids=lambda path: path.stem)
def test_gold_ms_gives_the_gold_segments_of_a_file_of_predict_2023(path):
    from benchmark.predict_2023 import to_frames

    for clip in json.loads(path.read_text())["clips"]:
        for level, spans in clip["gold_ms"].items():
            assert to_frames(seconds(spans), float(Fraction(clip["fps"])), clip["num_frames"]) == clip["gold"][level]


def v2023_build_bio():
    """`build_bio` of v2023 `data.py`, from the tag's text, since that module imports TensorFlow."""
    import ast

    import torch
    from datasets.public_dgs_corpus.load import VENDORED, git_show

    tree = ast.parse(git_show(VENDORED["data.py"], "sign_language_segmentation/src/data.py"))
    # the function, and the names it needs when it is defined and when it runs
    kept = [node for node in tree.body if getattr(node, "name", None) in ("Segment", "build_bio")
            or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "BIO")
            or (isinstance(node, ast.ImportFrom) and node.module == "typing")]
    names = {"torch": torch}
    # the text of the tag, as the prediction script vendors it
    exec(compile(ast.Module(kept, type_ignores=[]), "v2023 data.py", "exec"), names)  # noqa: S102
    return names["build_bio"]


@needs("torch")
@pytest.mark.parametrize("path", WITH_THRESHOLDS, ids=lambda path: path.stem)
def test_the_frame_labels_of_a_file_of_predict_2023_are_built_at_its_rate(path):
    import torch
    from benchmark.score import unrle

    build_bio = v2023_build_bio()
    for clip in json.loads(path.read_text())["clips"]:
        # the instants of the frames, as v2023 PoseSegmentsDataset makes them, at the file's rate
        timestamps = torch.div(torch.arange(0, clip["num_frames"]), float(Fraction(clip["fps"])))
        for level, spans in clip["gold_ms"].items():
            assert build_bio(clip["id"], timestamps, seconds(spans)).tolist() == unrle(clip["gold_bio"][level]).tolist()


@pytest.mark.parametrize("path", SIGNSUISSE, ids=lambda path: path.stem)
def test_a_signsuisse_file_has_no_phrase_gold(path):
    # its loader gives no phrase spans, and the 2023 script removes the phrase v2023 makes of the signs
    for clip in json.loads(path.read_text())["clips"]:
        assert clip["gold_ms"]["phrase"] == clip["gold"]["phrase"] == []
        assert clip["gold_bio"]["phrase"] == [[0, clip["num_frames"]]]


# --- a perfect model, in time, on the validation gold ---------------------------

def nearest_frame(instant: Fraction) -> int:
    """The frame nearest an instant given in frames, a half rounded up."""
    return math.floor(instant + Fraction(1, 2))


def perfect_model(name: str, where: tuple[str, str] | None = None, nearest: bool = False) -> dict:
    """IoU, % and mF1S of a perfect model at the frame rate of a committed file.

    For each distinct gold span, the model predicts the frames whose instants lie in
    it, or with `nearest` the frames from the one nearest its start to the one
    nearest its end; where two spans touch, both segments hold the frame they share,
    which no decoder gives. Scored as `score.py` scores a file: each clip with gold by
    `score_clip`, and the clips together by `aggregate`; with `where`, a key and a
    value, only the clips of `selected`, as `score.py --where KEY=VALUE`.
    """
    first, final = (nearest_frame, nearest_frame) if nearest else (math.ceil, math.floor)
    payload = json.loads((ROOT / "experiments" / "predictions" / f"{name}.json").read_text())
    scores = {}
    for level in ("sign", "phrase"):
        per_clip = []
        for clip in selected(payload["clips"], where, name):
            if not clip["gold_ms"][level]:
                continue
            fps, last = Fraction(clip["fps"]), clip["num_frames"] - 1    # 50.0 or 25, exact
            spans = dict.fromkeys((s["start"], s["end"]) for s in clip["gold_ms"][level])
            frames = [{"start": min(first(start * fps / 1000), last),
                       "end": min(final(end * fps / 1000), last)} for start, end in spans]
            frames = [f for f in frames if f["start"] <= f["end"]]
            per_clip.append(score_clip({**clip, "pred": {level: frames}}, level))
        row = aggregate(per_clip)
        scores[level] = (row["iou"], row["percentage"], row["mf1s"])
    return scores


def test_a_perfect_model_at_50_fps_scores_exactly_one():
    assert perfect_model("2026_shipped") == {"sign": (1.0, 1.0, 1.0), "phrase": (1.0, 1.0, 1.0)}


def test_a_perfect_model_at_25_fps_misses_the_instants_between_its_frames():
    # what score.py gives for this model on the validation gold: below 1, since the
    # gold bounds on the 20 ms grid that fall between its 40 ms instants have no frame
    assert perfect_model("2023_E1s_tuned") == {
        "sign": (0.9289053098584632, 1.0, 0.9271234712682191),
        "phrase": (0.9914985880734792, 1.0, 0.999741468459152)}


def test_the_inner_frame_oracle_on_signsuisse_scores_its_row_in_the_readme_and_is_not_a_ceiling():
    # experiments/README.md, Zero-shot on SignSuisse: IoU, % and mF1S of the first row,
    # rounded as score.py prints them, for each annotator and for both
    rows = {where: tuple(round(value, 3) for value in perfect_model("signsuisse_2026_shipped", where)["sign"])
            for where in (("annotator", "JV"), ("annotator", "ME"), None)}
    assert rows == {("annotator", "JV"): (0.907, 1.0, 0.961), ("annotator", "ME"): (0.942, 1.0, 0.992),
                    None: (0.924, 1.0, 0.977)}
    # and, as the README says, a model of the nearest frames scores above it
    inner_iou, _, inner_mf1s = perfect_model("signsuisse_2026_shipped")["sign"]
    nearest_iou, _, nearest_mf1s = perfect_model("signsuisse_2026_shipped", nearest=True)["sign"]
    assert nearest_iou > inner_iou and nearest_mf1s > inner_mf1s
