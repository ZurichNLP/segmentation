"""The mean row of `benchmark/score.py --mean`."""

import pytest
from benchmark.score import COLUMNS, LEVELS, format_table, mean_row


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
