"""What every loader of `datasets/` and every adapter of `experiments/` share.

One split vocabulary, `train`, `validation` and `test`: each loader takes the names of
the splits its corpus has and refuses any other, and the adapters give the loaders
upstream's splits (`train`, `dev`, `test`) through one table, `LOADER_SPLITS`. And one
shape of a clip, whatever the corpus: `clip_specs` of each loader gives `id`,
`pose_path`, `fps` and `spans`, the sign and phrase spans in seconds.

    cd segment-any-sign && pytest tests/test_loaders_and_adapters.py
"""

import pytest

# `youtube`, a corpus of three videos written by hand, and the paths file pointing at it
from tests.test_locations import UPSTREAM, needs, youtube


@needs("pose_format")
@pytest.mark.usefixtures("youtube")
@pytest.mark.parametrize("split", ["test", "dev"])
def test_the_youtube_loader_refuses_a_split_it_does_not_have(split):
    from datasets.youtube_sl25 import load as yt

    with pytest.raises(ValueError, match=f"not '{split}'"):
        next(yt.clip_specs(split))


@needs(*UPSTREAM)
@pytest.mark.usefixtures("youtube")
def test_the_youtube_adapter_refuses_the_test_split():
    """It used to read any split but validation as the training videos."""
    from experiments.youtube_dataset import YouTube25Dataset

    from sign_language_segmentation.datasets.common import Split

    with pytest.raises(ValueError, match="not 'test'"):
        YouTube25Dataset(split=Split.TEST)


@pytest.mark.parametrize("function", ["clip_specs_native", "clip_specs"])
def test_the_dgs_loader_refuses_dev(function):
    from datasets.public_dgs_corpus import load as dgs_data

    options = {"phrase": "glosses"} if function == "clip_specs" else {}
    with pytest.raises(ValueError, match="unknown split 'dev'"):
        next(getattr(dgs_data, function)("dev", **options))


def assert_the_one_shape(specs: list[dict]) -> None:
    """`id`, `pose_path`, `fps`, `spans` of both levels in seconds; `total_frames` and
    `group` where the loader has them."""
    assert specs
    for spec in specs:
        assert {"id", "pose_path", "fps", "spans"} <= set(spec) <= {
            "id", "pose_path", "fps", "spans", "total_frames", "group"}
        assert set(spec["spans"]) == {"sign", "phrase"}
        for span in spec["spans"]["sign"] + spec["spans"]["phrase"]:
            assert set(span) == {"start_time", "end_time"}


@needs("pose_format")
@pytest.mark.usefixtures("youtube")
def test_the_youtube_loader_gives_the_one_shape():
    from datasets.youtube_sl25 import load as yt

    specs = list(yt.clip_specs("all"))
    assert_the_one_shape(specs)
    assert all(not spec["spans"]["sign"] and spec["spans"]["phrase"] for spec in specs)


@needs("pympi")
def test_the_signsuisse_loader_gives_the_one_shape(tmp_path, set_locations, monkeypatch):
    from datasets.signsuisse import load

    from tests.test_signsuisse_load import write_eaf

    set_locations({"data.signsuisse.root": tmp_path})
    write_eaf(tmp_path, "111609", [(40, 420)], "ME")
    monkeypatch.setattr(load, "split_ids", lambda split: ["111609"])
    monkeypatch.setattr(load, "rate", lambda clip_id: "289/12")
    assert_the_one_shape(list(load.clip_specs("validation")))


@pytest.mark.parametrize("phrase", ["glosses", "sentence"])
def test_the_dgs_loader_gives_the_one_shape_with_the_spans_of_its_sentences(phrase, monkeypatch):
    """`clip_specs` of the DGS loader: the clips of `clip_specs_native`, written by hand
    here, with the spans of `sign_phrase_spans`."""
    from datasets.public_dgs_corpus import load as dgs_data

    sentences = [{"start_time": 0.5, "end_time": 2.0,
                  "glosses": [{"start_time": 0.6, "end_time": 0.9},
                              {"start_time": 1.0, "end_time": 1.8}]}]
    native = {"id": "1429910_a", "pose_path": "1429910_a.pose", "fps": 50.0,
              "total_frames": 120, "sentences": sentences}
    monkeypatch.setattr(dgs_data, "clip_specs_native",
                        lambda split, backup=None, splits_path=None: iter([native]))

    [spec] = list(dgs_data.clip_specs("validation", phrase))
    assert_the_one_shape([spec])
    assert spec == {**{key: native[key] for key in ("id", "pose_path", "fps", "total_frames")},
                    "spans": dgs_data.sign_phrase_spans(sentences, phrase=phrase)}
