"""What every loader of `datasets/` and every adapter of `experiments/` share.

One split vocabulary, `train`, `validation` and `test`: each loader takes the names of
the splits its corpus has and refuses any other, and the adapters give the loaders
upstream's splits (`train`, `dev`, `test`) through one table, `LOADER_SPLITS`. And one
shape of a clip, whatever the corpus: `clip_specs` of each loader gives `id`,
`pose_path`, `fps` and `spans`, the sign and phrase spans in seconds. And one
constructor of an adapter, `ProjectDataset`'s, which makes upstream's items of them;
an adapter is added by writing its module, which registers its dataset.

    cd segment-any-sign && pytest tests/test_loaders_and_adapters.py
"""

import pytest

from tests.project_files import ROOT

# `youtube`, a corpus of three videos written by hand, and the paths file pointing at it
from tests.test_locations import UPSTREAM, needs, youtube


@needs("pose_format")
@pytest.mark.usefixtures("youtube")
@pytest.mark.parametrize("split", ["test", "dev"])
def test_the_youtube_loader_refuses_a_split_it_does_not_have(split):
    from datasets.youtube_sl25 import load as yt

    with pytest.raises(ValueError, match=f"not '{split}'"):
        next(yt.clip_specs(split))


@needs("pose_format")
@pytest.mark.usefixtures("youtube")
def test_the_youtube_loader_filters_the_validation_videos_only_on_request(monkeypatch):
    """`dev_filter` keeps the validation videos that `dev_keep` names; without it, all."""
    from datasets.youtube_sl25 import load as yt

    def ids(**options):
        return [spec["id"] for spec in yt.clip_specs("validation", per_language=1, **options)]

    validation = ids()
    assert len(validation) == 2                 # one video of each of the two languages
    kept = validation[1:]
    monkeypatch.setattr(yt, "dev_keep", lambda per_language: set(kept))
    assert ids(dev_filter=True) == kept
    assert ids() == validation


@needs(*UPSTREAM)
@pytest.mark.usefixtures("youtube")
def test_the_youtube_adapter_refuses_the_test_split():
    """The YouTube adapter refuses the test split, which the corpus does not have."""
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


@needs(*UPSTREAM)
def test_an_adapter_that_names_only_its_loader_call_gets_the_settings_and_the_items():
    """The settings of a run come through `from_args`; the items are the clip specs in
    milliseconds, the rate as a float, the frame count from the header where the spec has
    none; `limit` keeps the first clips that have a span."""
    import argparse

    from experiments.dataset_adapter import ProjectDataset

    from sign_language_segmentation.datasets.common import Split
    from tests.test_locations import EXAMPLE_POSE, example_pose_header

    no_span = {"id": "a", "pose_path": "a.pose", "fps": 25.0, "total_frames": 20,
               "spans": {"sign": [], "phrase": []}}
    signs = {"id": "b", "pose_path": "b.pose", "fps": "289/12", "total_frames": 10,
             "spans": {"sign": [{"start_time": 0.04, "end_time": 0.42}], "phrase": []}}
    phrases = {"id": "c", "pose_path": str(EXAMPLE_POSE), "fps": 30,
               "spans": {"sign": [], "phrase": [{"start_time": 1.5, "end_time": 2.0}]}}

    class ByHand(ProjectDataset):
        @classmethod
        def clip_specs(cls, split):
            assert split == "validation"
            return iter([no_span, signs, phrases])

    def built(limit):
        args = argparse.Namespace(limit=limit, fps_resample=True, tempo_stretch=True)
        return ByHand.from_args(Split.DEV, args, num_frames=64, velocity=True, fps_aug=False,
                                frame_dropout=0.15, body_part_dropout=0.1)

    dataset = built(limit=None)
    assert (dataset.split, dataset.num_frames, dataset.velocity, dataset.fps_aug,
            dataset.frame_dropout, dataset.body_part_dropout, dataset.fps_resample,
            dataset.tempo_stretch) == (Split.DEV, 64, True, False, 0.15, 0.1, True, True)
    items = [{"id": "a", "pose_path": "a.pose", "fps": 25.0, "total_frames": 20,
              "glosses": [], "sentences": []},
             {"id": "b", "pose_path": "b.pose", "fps": 289 / 12, "total_frames": 10,
              "glosses": [{"start": 40.0, "end": 420.0}], "sentences": []},
             {"id": "c", "pose_path": str(EXAMPLE_POSE), "fps": 30.0,
              "total_frames": example_pose_header()[1],
              "glosses": [], "sentences": [{"start": 1500.0, "end": 2000.0}]}]
    assert dataset.items == items
    assert built(limit=2).items == items[1:]


@needs(*UPSTREAM)
@pytest.mark.parametrize("module", sorted(path.stem for path in (ROOT / "experiments").glob("*_dataset.py")))
def test_every_adapter_module_registers_a_dataset(module):
    """`registry` imports every `experiments/*_dataset.py` and names none of them."""
    import importlib

    from experiments.dataset_adapter import registry

    from sign_language_segmentation.datasets.common import DATASET_REGISTRY

    importlib.import_module(f"experiments.{module}")
    assert any(cls.__module__ == f"experiments.{module}" for cls in DATASET_REGISTRY.values())
    assert set(DATASET_REGISTRY.values()) <= set(registry().values())
