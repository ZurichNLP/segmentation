"""The selection metric of a run, and the levels it is computed over.

The mean mF1S of a validation set runs over the levels the run trains and the set
annotates (the `levels` of its adapter). `--select-on` picks the metric the best
checkpoint maximises, and refuses one whose levels the mean of the first set does
not run over. Labels, predictions and checkpoints written by hand; no data is read.

    cd segment-any-sign && pytest tests/test_validation_levels.py
"""

import json
import sys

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


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
@pytest.mark.parametrize("options, level", [
    (["--select-on", "sign_mf1s", "--levels", "phrase"], "sign"),
    (["--select-on", "phrase_mf1s", "--levels", "sign"], "phrase"),
    (["--select-on", "hm_iou", "--levels", "sign"], "phrase"),
    # the run trains both levels, the first set annotates the phrase level only
    (["--select-on", "sign_mf1s", "--val-datasets", "youtube_25,dgs_corpus"], "sign"),
])
def test_a_selection_metric_outside_the_mean_of_the_first_set_is_refused(options, level,
                                                                         monkeypatch):
    from experiments.validation_metrics import ValidationMetricsModel

    monkeypatch.setattr(ValidationMetricsModel, "val_dataset_levels",
                        ValidationMetricsModel.val_dataset_levels)
    with pytest.raises(SystemExit, match=f"--select-on {options[1]} needs the {level} level"):
        start_main(monkeypatch, *options)


@needs(*UPSTREAM)
@pytest.mark.usefixtures("project")
@pytest.mark.parametrize("value, monitor", [
    ("mean_mf1s", "validation_mean_mf1s"), ("hm_iou", "validation_hm_iou_ours"),
    ("sign_mf1s", "validation_sign_mf1s"), ("phrase_mf1s", "validation_phrase_mf1s")])
def test_the_run_monitors_the_metric_of_its_select_on(value, monitor, monkeypatch):
    from experiments import train
    from experiments.validation_metrics import ValidationMetricsModel

    def recorded(run_dir, args, mine, monitor):
        raise Reached(monitor)

    monkeypatch.setattr(ValidationMetricsModel, "val_dataset_levels",
                        ValidationMetricsModel.val_dataset_levels)
    monkeypatch.setattr(train, "link_slurm_log", lambda run_dir: None)
    monkeypatch.setattr(train, "write_run_config", recorded)
    with pytest.raises(Reached) as reached:
        start_main(monkeypatch, "--select-on", value)
    assert reached.value.args == (monitor,)


@needs(*UPSTREAM)
def test_each_level_of_the_mean_is_logged_at_validation_also_without_a_scored_clip(monkeypatch):
    """No clip has sign gold: validation logs sign mF1S 0.0, the value the mean counts.

    So `--select-on sign_mf1s` has its metric from the first validation. Training
    batches log only the levels they scored.
    """
    import torch
    from experiments.validation_metrics import ValidationMetricsModel, _empty

    model = ValidationMetricsModel(**SMALL)
    gold = {"sign": torch.tensor([[1, 1, 1, 1, 1]]), "sentence": torch.tensor([[1, 2, 3, 3, 1]])}
    batch = {"pose": torch.zeros(1, 5, 50, 3), "bio": gold}
    collected = _empty()
    model._accumulate(batch, collected, log_probs={level: one_hot_log_probs(gold[level][0].tolist())
                                                   for level in gold})
    logged = {}
    monkeypatch.setattr(model, "log", lambda name, value, **_: logged.__setitem__(name, value))
    for prefix in ("validation", "validation_dgs_corpus", "train"):
        model._log_collected(collected, prefix, None if prefix == "train" else ("sign", "sentence"))

    for prefix in ("validation", "validation_dgs_corpus"):
        assert logged[f"{prefix}_sign_mf1s"] == 0.0
        assert logged[f"{prefix}_phrase_mf1s"] == 1.0
        assert logged[f"{prefix}_mean_mf1s"] == 0.5
    assert "train_sign_mf1s" not in logged
    assert logged["train_phrase_mf1s"] == 1.0


@needs(*UPSTREAM)
@pytest.mark.parametrize("record, change", [
    ({"monitor_metric": "validation_phrase_mf1s"}, "x; selected on `validation_phrase_mf1s`"),
    ({"monitor_metric": "validation_mean_mf1s"}, "x"),
    (None, "x"),                                    # a checkpoint without the record
])
def test_the_added_row_names_the_selection_metric_when_it_is_not_the_mean(record, change,
                                                                         tmp_path, monkeypatch):
    import paths
    import torch
    from experiments import add_result_row

    run = "by_hand-2026.12.16"
    run_dir = paths.output("dist") / run
    run_dir.mkdir(parents=True)
    torch.save({"global_step": 7, **({"run_config": record} if record else {})},
               run_dir / "best.ckpt")
    scores = {"frame_f1": 0.5, "iou": 0.5, "percentage": 1.0, "mf1s": 0.5,
              "decode": "b-honouring"}
    youtube = tmp_path / "youtube_dev.json"
    youtube.write_text(json.dumps({"raw": scores, "filtered": scores}))
    readme = tmp_path / "README.md"
    readme.write_text(f"{add_result_row.TABLE_ANCHOR}\n|---|\n| 1 | `earlier` |\n")
    monkeypatch.setattr(sys, "argv", ["add_result_row.py", "--run", run, "--note", "x",
                                      "--youtube", str(youtube),
                                      "--dgs", str(tmp_path / "no_dgs.json"),
                                      "--readme", str(readme)])
    add_result_row.main()

    assert readme.read_text().splitlines()[-1].startswith(f"| 2 | `{run}` | {change} | 7 |")
