"""The SignSuisse clips, their gold and their split: `datasets/signsuisse/load.py`.

Run from `segment-any-sign/`:
    pytest tests/test_signsuisse_load.py

The corpus folder is a tmp_path with files written by hand; no test reads data.
"""

import sys
from collections import Counter
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tests.test_locations import EXAMPLE_POSE, UPSTREAM, needs


def write_eaf(folder, clip_id: str, spans: list[tuple[int, int]], annotator: str) -> None:
    """An ELAN file whose tier SIGN_MANUAL holds `spans` (ms), in the order given."""
    import pympi

    eaf = pympi.Elan.Eaf()
    eaf.add_tier("SIGN_MANUAL", ann=annotator)
    for start, end in spans:
        eaf.add_annotation("SIGN_MANUAL", start, end, "GLOSS")
    (folder / "example_segmentation" / "manual").mkdir(parents=True, exist_ok=True)
    eaf.to_file(str(folder / "example_segmentation" / "manual" / f"{clip_id}.eaf"))


@needs("pympi")
def test_gold_reads_the_sign_tier_in_seconds_in_time_order_and_its_annotator(tmp_path, set_locations):
    from datasets.signsuisse import load
    from metrics import whole_ms

    set_locations({"data.signsuisse.root": tmp_path})
    write_eaf(tmp_path, "111609", [(500, 900), (40, 420), (1000, 1400)], "JV")
    spans, annotator = load.gold("111609")
    assert spans == [{"start_time": 0.04, "end_time": 0.42}, {"start_time": 0.5, "end_time": 0.9},
                     {"start_time": 1.0, "end_time": 1.4}]
    assert annotator == "JV"
    # the milliseconds of the annotation come back whole, as a prediction file keeps them
    assert whole_ms(spans) == [{"start": 40, "end": 420}, {"start": 500, "end": 900},
                               {"start": 1000, "end": 1400}]


def test_validation_takes_50_clips_of_each_annotator_and_test_the_rest(tmp_path, set_locations,
                                                                       monkeypatch):
    from datasets.signsuisse import load

    set_locations({"data.signsuisse.root": tmp_path})
    annotator = {f"{n:06d}": "ME" if n % 3 == 0 else "JV" for n in range(150)}    # JV 100, ME 50
    monkeypatch.setattr(load, "load_test_examples", lambda folder: {clip_id: {} for clip_id in annotator})
    monkeypatch.setattr(load, "gold", lambda clip_id: ([], annotator[clip_id]))
    validation, test = load.split_ids("validation"), load.split_ids("test")
    assert Counter(annotator[clip_id] for clip_id in validation) == {"JV": 50, "ME": 50}
    assert sorted(validation + test) == sorted(annotator)
    assert validation == sorted(validation) and test == sorted(test)


def test_there_is_no_training_split():
    from datasets.signsuisse import load

    with pytest.raises(ValueError, match="the splits validation and test, not 'train'"):
        load.split_ids("train")


def fake_av(average_rate: Fraction, opened: list) -> SimpleNamespace:
    """PyAV as `rate` uses it: `av.open` of a video whose stream has `average_rate`."""
    class Container:
        streams = SimpleNamespace(video=[SimpleNamespace(average_rate=average_rate)])

        def __enter__(self):
            return self

        def __exit__(self, *exception):
            return False

    def open_video(path):
        opened.append(path)
        return Container()

    return SimpleNamespace(open=open_video)


@pytest.mark.parametrize("average_rate, expected", [(Fraction(25), 25), (Fraction(289, 12), "289/12")])
def test_the_rate_is_that_of_the_video_as_an_int_or_a_fraction_string(average_rate, expected, tmp_path,
                                                                      set_locations, monkeypatch):
    from datasets.signsuisse import load

    set_locations({"data.signsuisse.root": tmp_path})
    (tmp_path / "example_videos").mkdir()
    (tmp_path / "example_videos" / "111609.mp4").write_bytes(b"")
    opened = []
    monkeypatch.setitem(sys.modules, "av", fake_av(average_rate, opened))
    assert load.rate("111609") == expected
    assert Fraction(load.rate("111609")) == average_rate
    assert opened[0] == str(tmp_path / "example_videos" / "111609.mp4")


def test_a_clip_whose_video_is_missing_stops_with_an_error_that_names_both(tmp_path, set_locations,
                                                                          monkeypatch):
    from datasets.signsuisse import load

    set_locations({"data.signsuisse.root": tmp_path})
    (tmp_path / "example_videos").mkdir()
    monkeypatch.setitem(sys.modules, "av", fake_av(Fraction(25), []))
    with pytest.raises(FileNotFoundError, match=r"clip 111609: no video at .*example_videos/111609\.mp4"):
        load.rate("111609")


@needs(*UPSTREAM, "pympi")
def test_a_clip_comes_with_its_pose_rate_sign_spans_no_phrase_spans_and_annotator(tmp_path, set_locations,
                                                                                   monkeypatch):
    from datasets.signsuisse import load

    set_locations({"data.signsuisse.root": tmp_path})
    (tmp_path / "example_mediapipe").mkdir()
    (tmp_path / "example_mediapipe" / "111609.pose").write_bytes(EXAMPLE_POSE.read_bytes())
    write_eaf(tmp_path, "111609", [(40, 420)], "ME")
    monkeypatch.setattr(load, "split_ids", lambda split: ["111609"])
    monkeypatch.setattr(load, "rate", lambda clip_id: "289/12")
    [clip] = load.benchmark_clips("validation")
    assert len(clip["pose"].body.data) > 0
    assert {key: value for key, value in clip.items() if key != "pose"} == {
        "id": "111609", "fps": "289/12",
        "spans": {"sign": [{"start_time": 0.04, "end_time": 0.42}], "phrase": []},
        "group": {"annotator": "ME"}}


@needs("pympi")
def test_a_clip_spec_names_the_pose_file_without_reading_it(tmp_path, set_locations, monkeypatch):
    from datasets.signsuisse import load

    set_locations({"data.signsuisse.root": tmp_path})
    write_eaf(tmp_path, "111609", [(40, 420)], "ME")              # and no pose file
    monkeypatch.setattr(load, "split_ids", lambda split: ["111609"])
    monkeypatch.setattr(load, "rate", lambda clip_id: "289/12")
    assert list(load.clip_specs("validation")) == [{
        "id": "111609", "pose_path": str(tmp_path / "example_mediapipe" / "111609.pose"),
        "fps": "289/12", "spans": {"sign": [{"start_time": 0.04, "end_time": 0.42}], "phrase": []},
        "group": {"annotator": "ME"}}]
