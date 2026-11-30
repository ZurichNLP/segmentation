"""The mean row of `benchmark/score.py --mean`."""

import pytest
from benchmark.score import COLUMNS, LEVELS, format_table, mean_row


def scored(value: float) -> dict:
    """A row as `score_file` gives it, with every metric of both levels at `value`."""
    return {"model": "run", "decode": None, "dataset": "dgs", "split": "validation",
            "thresholds": {}, "clips": 1, "annotated_only": True,
            "levels": {level: dict.fromkeys(COLUMNS, value) for level in LEVELS}}


def test_mean_row_is_the_mean_of_the_unrounded_values_rounded_once():
    mean = mean_row([scored(0.1004), scored(0.1004), scored(0.1009)])
    assert mean["levels"]["phrase"]["mf1s"] == pytest.approx((0.1004 + 0.1004 + 0.1009) / 3)
    # rounded first, the rows are 0.100, 0.100 and 0.101, whose mean prints as 0.100
    assert format_table([mean]).splitlines()[-2].split()[-1] == "0.101"
