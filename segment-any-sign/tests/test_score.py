"""The mean row of `benchmark/score.py --mean`."""

import pytest
from benchmark.score import COLUMNS, LEVELS, format_table, mean_row


def scored(value: float, model: str = "run_s42") -> dict:
    """A row as `score_file` gives it, with every metric of both levels at `value`."""
    return {"model": model, "decode": None, "stored_decode": "b-honouring", "dataset": "dgs",
            "split": "validation", "thresholds": {}, "clips": 1, "annotated_only": True,
            "levels": {level: dict.fromkeys(COLUMNS, value) for level in LEVELS}}


def test_mean_row_is_the_mean_of_the_unrounded_values_rounded_once():
    mean = mean_row([scored(0.1004, "run_s42"), scored(0.1004, "run_s43"), scored(0.1009, "run_s44")])
    assert mean["model"] == "run (mean of 3)"
    assert mean["levels"]["phrase"]["mf1s"] == pytest.approx((0.1004 + 0.1004 + 0.1009) / 3)
    # rounded first, the rows are 0.100, 0.100 and 0.101, whose mean prints as 0.100
    lines = format_table([mean]).splitlines()
    phrase = dict(zip(lines[2].split("│")[2].split(), lines[4].split("│")[2].split()))
    assert phrase["mF1S"] == "0.101"


def test_mean_row_stops_on_files_of_two_runs():
    for models in (["06_dgs_control_s42", "06_dgs_from_youtube_s42"],
                   ["run_s42", "run_s42"],                          # the same seed twice
                   ["run", "run"]):                                 # no seed
        with pytest.raises(SystemExit, match="one run"):
            mean_row([scored(0.1, model) for model in models])
