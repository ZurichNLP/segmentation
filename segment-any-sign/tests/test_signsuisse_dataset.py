"""SignSuisse as a validation set of a training run: `experiments/signsuisse_dataset.py`.

The corpus folder is a tmp_path with files written by hand, and the rate of the clip
is given; no test reads data.

    cd segment-any-sign && pytest tests/test_signsuisse_dataset.py
"""

import pytest

# `project`, the fixture of the working directory, for the tests of `main()`
from tests.test_decoder_use import project, start_main
from tests.test_locations import EXAMPLE_POSE, UPSTREAM, example_pose_header, needs
from tests.test_signsuisse_load import write_eaf


@needs(*UPSTREAM)
@pytest.mark.parametrize("split", ["TRAIN", "TEST"])
def test_the_adapter_gives_the_validation_split_only(split):
    from experiments.signsuisse_dataset import SignSuisseDataset

    from sign_language_segmentation.datasets.common import Split

    with pytest.raises(ValueError, match="signsuisse is for validation only"):
        SignSuisseDataset(split=Split[split])


@needs(*UPSTREAM, "pympi")
def test_a_validation_item_is_the_clip_at_its_exact_rate_with_unk_phrase_labels(tmp_path,
                                                                               set_locations,
                                                                               monkeypatch):
    from datasets.signsuisse import load
    from experiments.signsuisse_dataset import SignSuisseDataset

    from sign_language_segmentation.utils.bio import BIO

    set_locations({"data.signsuisse.root": tmp_path})
    (tmp_path / "example_mediapipe").mkdir()
    (tmp_path / "example_mediapipe" / "111609.pose").write_bytes(EXAMPLE_POSE.read_bytes())
    write_eaf(tmp_path, "111609", [(40, 420)], "ME")
    monkeypatch.setattr(load, "split_ids", lambda split: ["111609"])
    monkeypatch.setattr(load, "rate", lambda clip_id: "289/12")

    dataset = SignSuisseDataset()
    assert dataset.items == [{"id": "111609",
                              "pose_path": str(tmp_path / "example_mediapipe" / "111609.pose"),
                              "fps": 289 / 12, "total_frames": example_pose_header()[1],
                              "glosses": [{"start": 40.0, "end": 420.0}], "sentences": []}]
    datum = dataset[0]
    assert datum["timestamps"][1].item() == pytest.approx(12 / 289)       # not 1/24 or 1/30
    assert (datum["bio"]["sentence"] == BIO["UNK"]).all()
    assert (datum["bio"]["sign"] == BIO["B"]).sum() == 1


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
def test_an_evaluation_only_set_cannot_be_the_first_validation_set(monkeypatch):
    with pytest.raises(SystemExit, match="signsuisse is for evaluation only and cannot select "
                                         "the checkpoint"):
        start_main(monkeypatch, "--val-datasets", "signsuisse,dgs_corpus")


@needs(*UPSTREAM)
def test_figures_are_drawn_for_the_sets_whose_clips_plot_segmentation_reads():
    from experiments.dataset_adapter import figure_sets

    assert figure_sets(["dgs_corpus", "signsuisse", "youtube_25"]) == ["dgs_corpus", "youtube_25"]
