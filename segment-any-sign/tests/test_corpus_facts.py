"""The facts of a corpus, which `train.py` reads from the adapter of its dataset.

An adapter (`experiments/dataset_adapter.py`) declares the folder and the loader of its
corpus, whether the data report describes it, and what scores a run on it when training
ends. `train.py` reads them rather than the name of a dataset: each test gives the facts to
a stand-in adapter registered under a name of its own, or trains on YouTube-SL-25, and
looks at what the run does. The class weights of a run are measured on one dataset, which
must annotate every level the run trains: those tests give the function that measures them
a dataset of one clip, made by hand.

    cd segment-any-sign && pytest tests/test_corpus_facts.py
"""

import argparse
import sys
from pathlib import Path

import pytest

# `project`, the fixture of the working directory, for the tests of `main()`
from tests.test_decoder_use import project
from tests.test_locations import UPSTREAM, needs
from tests.test_train_outputs import start_training


def stand_in(monkeypatch, name: str, **facts):
    """An adapter of both levels registered as `name`, with `facts`; it reads no data."""
    from experiments.dataset_adapter import ProjectDataset, registry

    adapter = type("ByHand", (ProjectDataset,), {"dataset_name": name, **facts})
    monkeypatch.setitem(registry(), name, adapter)
    return adapter


def start_without_limit(monkeypatch, *arguments) -> dict:
    """`start_training`, but `main()` is given no `--limit`: a run that is not throwaway."""
    from experiments import train

    main = train.main

    def without_limit():
        at = sys.argv.index("--limit")
        del sys.argv[at:at + 2]
        main()

    monkeypatch.setattr(train, "main", without_limit)
    return start_training(monkeypatch, "--run_name", "by_hand", *arguments)


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
def test_a_youtube_run_records_the_youtube_loader_and_folder(tmp_path, monkeypatch, set_locations):
    set_locations({"data.youtube_sl25.root": tmp_path / "youtube"})
    args = start_training(monkeypatch, "--datasets", "youtube_25")["args"]

    assert args["data_loader"] == "datasets/youtube_sl25/load.py"
    assert args["corpus"] == args["poses"] == str(tmp_path / "youtube")


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
def test_levels_auto_are_the_levels_of_the_adapter_of_a_dataset_of_any_name(monkeypatch):
    stand_in(monkeypatch, "by_hand", levels=("sentence",))
    assert start_training(monkeypatch, "--datasets", "by_hand")["args"]["levels"] == "phrase"


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
def test_levels_auto_of_two_datasets_are_the_union_of_their_levels(monkeypatch):
    record = start_training(monkeypatch, "--datasets", "dgs_corpus,youtube_25")
    assert record["args"]["levels"] == "both"


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
def test_a_youtube_run_without_max_steps_gets_the_default_of_every_dataset(monkeypatch):
    assert start_training(monkeypatch, "--datasets", "youtube_25")["args"]["max_steps"] == 5000


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
@pytest.mark.parametrize("report", [True, False])
def test_the_data_report_is_written_for_a_corpus_whose_adapter_asks_for_it(report, monkeypatch):
    from experiments import train

    stand_in(monkeypatch, "by_hand", data_report=report)
    written = []
    monkeypatch.setattr(train, "write_data_report",
                        lambda run_dir, phrase: written.append(run_dir) or {"splits": {}})
    start_without_limit(monkeypatch, "--datasets", "by_hand")

    assert len(written) == (1 if report else 0)


@needs(*UPSTREAM)
def test_the_end_of_a_run_scores_a_set_with_the_script_its_adapter_names(tmp_path, monkeypatch):
    """A stand-in whose scorer is `eval_youtube`: scored by `eval_youtube.py`, as YouTube is."""
    import subprocess

    from experiments import train

    stand_in(monkeypatch, "by_hand", scorer=classmethod(lambda cls: "eval_youtube"))
    run_dir = tmp_path / "_scratch_by_hand-2026.12.21"
    run_dir.mkdir()
    (run_dir / "best.ckpt").write_bytes(b"")
    ran = []
    done = subprocess.CompletedProcess
    monkeypatch.setattr(subprocess, "run", lambda step, **options: ran.append(step) or done(step, 0, "", ""))
    train.evaluate_best_checkpoint(run_dir, phrase="glosses", split="validation", val_datasets="by_hand")

    scripts = [Path(step[1]).name for step in ran]
    assert "eval_youtube.py" in scripts
    assert "predict_2026.py" not in scripts


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
def test_the_names_of_the_datasets_are_read_without_the_spaces_around_them(tmp_path, monkeypatch,
                                                                          set_locations):
    """Upstream trains on `--datasets "dgs_corpus, youtube_25"` as on "dgs_corpus,youtube_25":
    the record names the loaders of both, and the run validates on both."""
    set_locations({"data.youtube_sl25.root": tmp_path / "youtube"})
    args = start_training(monkeypatch, "--datasets", "dgs_corpus, youtube_25",
                          "--val-datasets", "dgs_corpus, youtube_25")["args"]

    assert args["datasets"] == args["val_datasets"] == "dgs_corpus,youtube_25"
    assert args["data_loader"] == ("datasets/public_dgs_corpus/load.py (archive, native fps),"
                                   "datasets/youtube_sl25/load.py")


def one_clip(monkeypatch, **spans) -> argparse.Namespace:
    """A dataset of one clip of 100 frames at 25 fps with `spans`, by upstream's keys,
    registered in upstream's registry as `one_clip`; and the options of a run on it."""
    from sign_language_segmentation.datasets import common

    class OneClip:
        def __init__(self):
            self.items = [{"id": "clip", "total_frames": 100, "fps": 25.0, "glosses": [],
                           "sentences": [], **spans}]

        @classmethod
        def from_args(cls, split, args, **kwargs):
            return cls()

    monkeypatch.setitem(common.DATASET_REGISTRY, "one_clip", OneClip)
    return argparse.Namespace(datasets="one_clip", num_frames=1024, velocity=False,
                              phrase="glosses")


@needs(*UPSTREAM)
@pytest.mark.parametrize("scheme", ["inverse", "inverse-b"])
@pytest.mark.parametrize("weights_from", [None, "one_clip"])
def test_class_weights_stop_a_run_whose_source_has_no_span_of_a_level_it_trains(
        scheme, weights_from, monkeypatch):
    """As YouTube-SL-25, a source with phrases and no sign: no weights for both levels."""
    from experiments.train import inverse_class_weights

    args = one_clip(monkeypatch, sentences=[{"start": 0, "end": 2000}])
    if weights_from:
        args.datasets = "dgs_corpus"
    with pytest.raises(SystemExit) as stop:
        inverse_class_weights(args, ("sign", "sentence"), scheme=scheme, source=weights_from)

    message = str(stop.value)
    assert message.startswith("one_clip, the dataset the class weights are measured on")
    assert ("(--weights-from)" if weights_from else "(the first of --datasets)") in message
    assert "has no sign span, and this run trains the sign level" in message
    assert "with --weights-from" in message and "with --class-weights" in message


@needs(*UPSTREAM)
def test_class_weights_of_a_source_with_both_levels_are_measured(monkeypatch):
    from experiments.train import inverse_class_weights

    # one sign of 0.4 s (10 frames) and one phrase of 2 s (50) in 100 frames
    args = one_clip(monkeypatch, glosses=[{"start": 0, "end": 400}],
                    sentences=[{"start": 0, "end": 2000}])

    # in upstream's order UNK, O, B, I: total / count, and for inverse-b B at I / B
    assert inverse_class_weights(args, ("sign", "sentence"), scheme="inverse") == {
        "sign": [0.0, pytest.approx(100 / 90), 100.0, pytest.approx(100 / 9)],
        "sentence": [0.0, 2.0, 100.0, pytest.approx(100 / 49)]}
    assert inverse_class_weights(args, ("sign", "sentence"), scheme="inverse-b") == {
        "sign": [0.0, 1.0, 9.0, 1.0], "sentence": [0.0, 1.0, 49.0, 1.0]}
