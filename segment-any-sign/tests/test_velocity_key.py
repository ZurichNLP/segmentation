"""The velocity of a run's input, kept in its checkpoints and read from there.

A run keeps `--velocity` as the hyperparameter `velocity` of every checkpoint
(`ValidationMetricsModel`); `load_checkpoint` of benchmark/predict_2026.py reads it from
the file, and `takes_velocity` gives a model its input from it, from `pose_dims` for a
model that keeps none, and refuses a kept value that `pose_dims` contradicts: when the
model is loaded, so that a script stops before its first clip.

    cd segment-any-sign && pytest tests/test_velocity_key.py
"""

import argparse
import json
import types

import pytest

# `project`, the fixture of the working directory, for the tests of `main()`
from tests.test_decoder_use import SMALL, checkpoint_of, project
from tests.test_locations import UPSTREAM, needs
from tests.test_train_outputs import start_training

#: SMALL with the velocity it takes, 6 values per joint
SMALL_VELOCITY = {**SMALL, "pose_dims": (50, 6)}


def hyper_parameters(path) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)["hyper_parameters"]


@needs(*UPSTREAM)
@pytest.mark.parametrize("velocity, dims", [(True, SMALL_VELOCITY), (False, SMALL), (None, SMALL)])
def test_a_model_keeps_the_velocity_it_is_given_and_none_without(velocity, dims, tmp_path,
                                                                 monkeypatch):
    from experiments.validation_metrics import ValidationMetricsModel

    monkeypatch.setattr(ValidationMetricsModel, "velocity", velocity)
    stored = hyper_parameters(checkpoint_of(ValidationMetricsModel(**dims), tmp_path / "best.ckpt"))
    assert stored.get("velocity", "none") == ("none" if velocity is None else velocity)


@needs(*UPSTREAM)
@pytest.mark.parametrize("velocity, dims", [(True, SMALL), (False, SMALL_VELOCITY)])
def test_a_model_whose_velocity_contradicts_its_pose_dims_is_not_built(velocity, dims,
                                                                       monkeypatch):
    from experiments.validation_metrics import ValidationMetricsModel

    monkeypatch.setattr(ValidationMetricsModel, "velocity", velocity)
    with pytest.raises(ValueError, match=f"velocity={velocity}.*pose_dims"):
        ValidationMetricsModel(**dims)


def model(pose_dims=(50, 3), **attributes):
    """A stand-in model: hyperparameters, and the attributes `load_checkpoint` sets."""
    return types.SimpleNamespace(hparams=argparse.Namespace(pose_dims=pose_dims), **attributes)


def test_takes_velocity_takes_the_kept_value_else_the_rule_and_refuses_a_contradiction():
    from benchmark.predict_2026 import takes_velocity

    assert takes_velocity(model((50, 6), stored_velocity=True)) is True
    assert takes_velocity(model((50, 3), stored_velocity=False)) is False
    # kept by none: the rule on pose_dims
    assert takes_velocity(model((50, 3), stored_velocity=None)) is False
    assert takes_velocity(model((50, 6), stored_velocity=None)) is True
    # a model still training keeps it in its hyperparameters
    training = types.SimpleNamespace(hparams=argparse.Namespace(pose_dims=(50, 6), velocity=True))
    assert takes_velocity(training) is True
    # a loaded model whose file keeps none: its hyperparameters are not read
    loaded = types.SimpleNamespace(hparams=argparse.Namespace(pose_dims=(50, 3), velocity=True),
                                   stored_velocity=None)
    assert takes_velocity(loaded) is False
    with pytest.raises(ValueError, match="velocity=True.*pose_dims are \\(50, 3\\)"):
        takes_velocity(model((50, 3), stored_velocity=True))


@needs(*UPSTREAM, "safetensors")
@pytest.mark.parametrize("velocity", [True, None])
def test_load_checkpoint_reads_the_kept_velocity_from_a_checkpoint_and_from_an_export(
        velocity, tmp_path, monkeypatch):
    from benchmark.predict_2026 import load_checkpoint
    from experiments.validation_metrics import ValidationMetricsModel
    from safetensors.torch import save_file

    monkeypatch.setattr(ValidationMetricsModel, "velocity", velocity)
    built = ValidationMetricsModel(**SMALL_VELOCITY)
    path = checkpoint_of(built, tmp_path / "best.ckpt")
    assert load_checkpoint(str(path)).stored_velocity == velocity

    export = tmp_path / "export"
    export.mkdir()
    config = {**SMALL_VELOCITY, "pose_dims": [50, 6],
              **({"velocity": velocity} if velocity is not None else {})}
    (export / "config.json").write_text(json.dumps(config))
    save_file(built.state_dict(), str(export / "model.safetensors"))
    assert load_checkpoint(str(export)).stored_velocity == velocity
    assert load_checkpoint(str(export / "model.safetensors")).stored_velocity == velocity


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
@pytest.mark.parametrize("option, dims", [("on", SMALL_VELOCITY), ("off", SMALL)])
def test_a_run_keeps_its_velocity_option_in_its_checkpoints(option, dims, tmp_path, monkeypatch):
    """`main()` with `--velocity`, and a stand-in for upstream's training that builds the
    model of the run, as upstream's does, and writes a checkpoint of it."""
    written = []

    def training(monitor_metric):
        import sign_language_segmentation.train as upstream_train

        model = upstream_train.PoseTaggingModel(**dims)
        written.append(hyper_parameters(checkpoint_of(model, tmp_path / "best.ckpt")))

    start_training(monkeypatch, "--velocity", option, training=training)
    assert written[0]["velocity"] == (option == "on")


@needs(*UPSTREAM)
def test_eval_youtube_stops_on_a_checkpoint_whose_velocity_contradicts_its_pose_dims(
        tmp_path, monkeypatch):
    """Before any clip: the error is not taken for one more clip that cannot be scored."""
    import torch
    from experiments import eval_youtube
    from experiments.validation_metrics import ValidationMetricsModel

    monkeypatch.setattr(ValidationMetricsModel, "velocity", None)
    path = checkpoint_of(ValidationMetricsModel(**SMALL), tmp_path / "best.ckpt")
    state = torch.load(path, map_location="cpu", weights_only=False)
    state["hyper_parameters"]["velocity"] = True     # its pose_dims, (50, 3), have none
    torch.save(state, path)

    with pytest.raises(ValueError, match="velocity=True.*pose_dims"):
        eval_youtube.score(path, dev_filter=False, device="cpu")
