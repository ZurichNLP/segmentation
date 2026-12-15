"""The DGS clips a prediction script reads, with their gold spans: `benchmark_clips` of the loader.

Run from `segment-any-sign/`:
    pytest tests/test_benchmark_clips.py

One hand-made clip stands for the corpus: the loader's two readers are replaced, so no
test reads data.
"""

import pytest

# one sentence of two glosses, in seconds, as the loader's readers give it
GLOSSES = [{"start_time": 0.5, "end_time": 0.9}, {"start_time": 1.0, "end_time": 1.4}]
CLIP = {"id": "1234567_a", "pose": "a pose", "fps": 50.0,
        "sentences": [{"start_time": 0.3, "end_time": 1.6, "glosses": GLOSSES}]}


@pytest.fixture
def calls(monkeypatch):
    """Replace both readers by the hand-made clip; the list records which was called, and how."""
    from datasets.public_dgs_corpus import load as dgs_data

    calls = []

    def native(split):
        calls.append(("native", split))
        return iter([CLIP])

    def tfds(split, fps):
        calls.append(("tfds", split, fps))
        return iter([{**CLIP, "fps": fps}])

    monkeypatch.setattr(dgs_data, "iter_clips_native", native)
    monkeypatch.setattr(dgs_data, "iter_clips", tfds)
    return calls


@pytest.mark.parametrize("phrase, phrase_spans", [
    ("glosses", [{"start_time": 0.5, "end_time": 1.4}]),             # the gloss extent
    ("sentence", [{"start_time": 0.3, "end_time": 1.6}]),
])
def test_a_clip_comes_with_its_sign_and_phrase_spans(calls, phrase, phrase_spans):
    from datasets.public_dgs_corpus import load as dgs_data

    clips = list(dgs_data.benchmark_clips("validation", source="native", fps=25, phrase=phrase))
    assert clips == [{"id": "1234567_a", "pose": "a pose", "fps": 50.0,
                      "spans": {"sign": GLOSSES, "phrase": phrase_spans}}]
    assert calls == [("native", "validation")]


def test_the_tfds_source_reads_the_build_at_the_rate_given(calls):
    from datasets.public_dgs_corpus import load as dgs_data

    clips = list(dgs_data.benchmark_clips("validation", source="tfds", fps=25, phrase="glosses"))
    assert calls == [("tfds", "validation", 25)]
    assert clips[0]["fps"] == 25


def test_an_unknown_source_is_an_error(calls):
    from datasets.public_dgs_corpus import load as dgs_data

    with pytest.raises(ValueError, match="source must be 'native' or 'tfds'"):
        list(dgs_data.benchmark_clips("validation", source="video", fps=25, phrase="glosses"))
    assert calls == []
