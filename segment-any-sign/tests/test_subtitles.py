"""The subtitle cues of YouTube-SL-25, as `parse_vtt` reads them: times, order and text.

Training reads only the times, which the cue cache keeps; the figures read the text.
On subtitle files written by hand.

    cd segment-any-sign && pytest tests/test_subtitles.py
"""

from tests.test_locations import VTT

#: cues out of time order, one on two lines, and two that do not end after they start
OUT_OF_ORDER = """WEBVTT

00:00:05.000 --> 00:00:06.000
second
line

00:00:01.000 --> 00:00:02.000
first

00:00:03.000 --> 00:00:03.000
no time at all

00:00:04.000 --> 00:00:03.500
ends before it starts
"""


def cues_of(text: str, folder) -> list[tuple]:
    from datasets.youtube_sl25.load import parse_vtt

    path = folder / "cues.vtt"
    path.write_text(text)
    return [(cue["start_time"], cue["end_time"], cue["text"]) for cue in parse_vtt(str(path))]


def test_parse_vtt_keeps_the_text_of_each_cue(tmp_path):
    # the [Music] cue is a sound marker: dropped, as before
    assert cues_of(VTT, tmp_path) == [(1.0, 2.5, "hello"), (65.25, 66.0, "world")]


def test_parse_vtt_keeps_the_cues_that_end_after_they_start_in_time_order(tmp_path):
    assert cues_of(OUT_OF_ORDER, tmp_path) == [(1.0, 2.0, "first"), (5.0, 6.0, "second line")]
