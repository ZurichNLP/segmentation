"""`benchmark/score.py`: the mean row of `--mean`, and the gold times a file must hold."""

import json

import pytest
from benchmark.score import COLUMNS, LEVELS, format_table, mean_row, score_file


def scored(value: float, model: str = "run_s42", **fields) -> dict:
    """A row as `score_file` gives it, with every metric of both levels at `value`."""
    return {"model": model, "decode": None, "stored_decode": "b-honouring", "dataset": "dgs",
            "split": "validation", "thresholds": {}, "clips": 1, "annotated_only": True,
            "levels": {level: dict.fromkeys(COLUMNS, value) for level in LEVELS}, **fields}


def test_mean_row_is_the_mean_of_the_unrounded_values_rounded_once():
    mean = mean_row([scored(0.1004, "run_s42"), scored(0.1004, "run_s43"), scored(0.1009, "run_s44")])
    assert mean["model"] == "run (mean of 3)"
    assert mean["levels"]["phrase"]["mf1s"] == pytest.approx((0.1004 + 0.1004 + 0.1009) / 3)
    # rounded first, the rows are 0.100, 0.100 and 0.101, whose mean prints as 0.100
    lines = format_table([mean]).splitlines()
    phrase = dict(zip(lines[2].split("│")[2].split(), lines[4].split("│")[2].split()))
    assert phrase["mF1S"] == "0.101"


# Each case differs from seeds of one run in one condition only.
NOT_SEEDS_OF_ONE_RUN = {
    "two runs": [scored(0.1, "06_dgs_control_s42"), scored(0.1, "06_dgs_from_youtube_s43")],
    "the same seed twice": [scored(0.1, "run_s42"), scored(0.1, "run_s42")],
    "no seed": [scored(0.1, "run"), scored(0.1, "run")],
    "another dataset": [scored(0.1, "run_s42"), scored(0.1, "run_s43", dataset="other")],
    "another split": [scored(0.1, "run_s42"), scored(0.1, "run_s43", split="test")],
    "other thresholds": [scored(0.1, "run_s42"), scored(0.1, "run_s43", thresholds={"sign": [50.0, 50.0]})],
    "another decoder": [scored(0.1, "run_s42"), scored(0.1, "run_s43", stored_decode="b-ignoring")],
    "one file": [scored(0.1, "run_s42")],
}


@pytest.mark.parametrize("case", NOT_SEEDS_OF_ONE_RUN)
def test_mean_row_stops_unless_the_files_are_seeds_of_one_run(case):
    with pytest.raises(SystemExit, match="one run"):
        mean_row(NOT_SEEDS_OF_ONE_RUN[case])


def test_mean_row_takes_an_earlier_name_of_the_same_decoder():
    mean = mean_row([scored(0.1, "run_s42"), scored(0.1, "run_s43", stored_decode="2023")])
    assert mean["model"] == "run (mean of 2)"


def prediction_file(tmp_path, **clip_fields):
    """A file of one clip of 4 frames at 50 fps, with nothing predicted."""
    clip = {"id": "by_hand", "num_frames": 4, "fps": 50.0, "gold": {"sign": [{"start": 1, "end": 2}]},
            "pred": {"sign": []}, "gold_bio": {"sign": [[0, 1], [1, 1], [2, 1], [0, 1]]},
            "pred_bio": {"sign": [[0, 4]]}, **clip_fields}
    path = tmp_path / "by_hand.json"
    path.write_text(json.dumps({"model": "by hand", "thresholds": {}, "clips": [clip]}))
    return path


def test_a_file_without_gold_times_is_refused_with_its_name(tmp_path):
    with pytest.raises(SystemExit, match=r"by_hand\.json: a clip holds no gold times"):
        score_file(prediction_file(tmp_path))


def test_the_gold_times_decide_which_clips_are_annotated(tmp_path):
    # gold in frames, none in time: the level is not scored
    row = score_file(prediction_file(tmp_path, gold_ms={"sign": []}))
    assert row["levels"]["sign"] is None
    row = score_file(prediction_file(tmp_path, gold_ms={"sign": [{"start": 20, "end": 40}]}))
    assert row["levels"]["sign"]["iou"] == 0.0


def grouped_file(tmp_path, model: str):
    """A file of two clips of 4 frames at 50 fps, one per annotator: the gold span of
    A's clip is predicted exactly, nothing is predicted in B's."""
    def clip(annotator: str, pred: list, pred_bio: list) -> dict:
        return {"id": f"clip_{annotator}", "num_frames": 4, "fps": 50.0, "group": {"annotator": annotator},
                "gold_ms": {"sign": [{"start": 20, "end": 40}], "phrase": []},
                "gold": {"sign": [{"start": 1, "end": 2}], "phrase": []}, "pred": {"sign": pred, "phrase": []},
                "gold_bio": {"sign": [[0, 1], [1, 1], [2, 1], [0, 1]], "phrase": [[0, 4]]},
                "pred_bio": {"sign": pred_bio, "phrase": [[0, 4]]}}
    path = tmp_path / f"{model}.json"
    path.write_text(json.dumps({"model": model, "thresholds": {}, "clips": [
        clip("A", [{"start": 1, "end": 2}], [[0, 1], [1, 1], [2, 1], [0, 1]]),
        clip("B", [], [[0, 4]])]}))
    return path


def test_where_scores_the_clips_of_one_group_and_the_row_says_which(tmp_path):
    path = grouped_file(tmp_path, "run_s42")
    a, b = score_file(path, where=("annotator", "A")), score_file(path, where=("annotator", "B"))
    assert (a["clips"], a["where"], a["levels"]["sign"]["iou"]) == (1, "annotator=A", 1.0)
    assert (b["clips"], b["where"], b["levels"]["sign"]["iou"]) == (1, "annotator=B", 0.0)
    both = score_file(path)
    assert both["clips"] == 2 and "where" not in both
    assert 0.0 < both["levels"]["sign"]["iou"] < 1.0


def test_where_that_no_clip_meets_is_refused_with_the_file_name(tmp_path):
    with pytest.raises(SystemExit, match=r"run_s42\.json: no clip has annotator=C"):
        score_file(grouped_file(tmp_path, "run_s42"), where=("annotator", "C"))


def test_where_works_with_mean(tmp_path, monkeypatch, capsys):
    import sys

    from benchmark import score

    out = tmp_path / "rows.json"
    files = [str(grouped_file(tmp_path, f"run_s{seed}")) for seed in (42, 43)]
    monkeypatch.setattr(sys, "argv", ["score.py", *files, "--where", "annotator=A", "--mean", "--out", str(out)])
    score.main()
    rows = json.loads(out.read_text())
    assert [row["model"] for row in rows] == ["run_s42", "run_s43", "run (mean of 2)"]
    assert all(row["where"] == "annotator=A" and row["clips"] == 1 for row in rows)
    assert rows[-1]["levels"]["sign"]["iou"] == 1.0
    assert capsys.readouterr().out.startswith("clips whose group holds annotator=A\n")
