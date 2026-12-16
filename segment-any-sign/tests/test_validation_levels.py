"""The levels the selection metric of a run is computed over.

The mean mF1S of a validation set runs over the levels the run trains and the set
annotates (the `levels` of its adapter). Labels and predictions written by hand; no
data is read.

    cd segment-any-sign && pytest tests/test_validation_levels.py
"""

import pytest

# `project`, the fixture of the working directory, for the tests of `main()`
from tests.test_decoder_use import SMALL, Reached, one_hot_log_probs, project, start_main
from tests.test_locations import UPSTREAM, needs


@needs(*UPSTREAM)
def test_the_mean_of_a_set_runs_over_the_levels_it_annotates(monkeypatch):
    """The same labels in two sets: one annotates both levels, the other the sign level only.

    The sign segment is found and the phrase is not, so sign mF1S is 1 and phrase
    mF1S 0. The phrase labels of the second set are scored too: what decides the
    mean is the levels the set declares, not the labels it holds.
    """
    import torch
    from experiments.validation_metrics import ValidationMetricsModel

    model = ValidationMetricsModel(**SMALL)                 # trains both levels
    monkeypatch.setattr(model, "val_dataset_names", ("both_levels", "sign_only"))
    monkeypatch.setattr(model, "val_dataset_levels", (("sign", "sentence"), ("sign",)))
    gold = torch.tensor([[1, 2, 3, 3, 1]])                  # upstream ids: O=1, B=2, I=3
    batch = {"pose": torch.zeros(1, 5, 50, 3), "bio": {"sign": gold, "sentence": gold}}
    log_probs = {"sign": one_hot_log_probs([1, 2, 3, 3, 1]),
                 "sentence": one_hot_log_probs([1, 1, 1, 1, 1])}

    model.on_validation_epoch_start()
    for name in model.val_dataset_names:
        model._accumulate(batch, model._val_collected[name], log_probs=log_probs)
    logged = {}
    monkeypatch.setattr(model, "log", lambda name, value, **_: logged.__setitem__(name, value))
    model.on_validation_epoch_end()

    for name in ("both_levels", "sign_only"):
        assert logged[f"validation_{name}_sign_mf1s"] == 1.0
        assert logged[f"validation_{name}_phrase_mf1s"] == 0.0
    assert logged["validation_both_levels_mean_mf1s"] == 0.5
    assert logged["validation_sign_only_mean_mf1s"] == 1.0
    # the first set selects the checkpoint
    assert logged["validation_mean_mf1s"] == 0.5


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
def test_the_model_gets_the_levels_each_validation_set_annotates(monkeypatch):
    from experiments import train
    from experiments.validation_metrics import ValidationMetricsModel

    def next_step(args):
        raise Reached

    # put back after the test: main() sets it for the run it starts
    monkeypatch.setattr(ValidationMetricsModel, "val_dataset_levels",
                        ValidationMetricsModel.val_dataset_levels)
    monkeypatch.setattr(train, "dry_run", next_step)
    with pytest.raises(Reached):
        start_main(monkeypatch, "--dry-run", "--val-datasets", "dgs_corpus,youtube_25")
    assert ValidationMetricsModel.val_dataset_levels == (("sign", "sentence"), ("sentence",))


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
def test_a_validation_set_that_annotates_no_level_the_run_trains_is_refused(monkeypatch):
    from experiments.validation_metrics import ValidationMetricsModel

    monkeypatch.setattr(ValidationMetricsModel, "val_dataset_levels",
                        ValidationMetricsModel.val_dataset_levels)
    with pytest.raises(SystemExit, match="youtube_25 annotates the phrase level, which "
                                         "this run does not train"):
        start_main(monkeypatch, "--levels", "sign", "--val-datasets", "dgs_corpus,youtube_25")
