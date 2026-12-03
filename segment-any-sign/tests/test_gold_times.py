"""The gold spans of a prediction file in whole milliseconds: `load.whole_ms`.

Run from `segment-any-sign/`:
    pytest tests/test_gold_times.py
"""

import pytest
from datasets.public_dgs_corpus.load import whole_ms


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
