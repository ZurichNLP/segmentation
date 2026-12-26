"""Launch a 2026-style training run on the benchmark's own DGS clips.

Thin wrapper. The training loop, model, augmentation and checkpointing are
upstream's — this only swaps the dataset for `dgs_corpus`
([`dgs_dataset.py`](dgs_dataset.py)) so a run trains on exactly the clips,
filters and gold that [`../benchmark/`](../benchmark/) scores, and then calls
`sign_language_segmentation.train.train()` unchanged.

`main()` resolves every option of a run first (`resolve_options`), then replaces the
names of upstream's package that a run needs replaced (`patch_upstream`), then trains.

Every hyperparameter is upstream's `args.py`; anything not passed keeps its 2026
default **except** for the overrides below. Augmentation and all three dropouts
are on by default since 2026-09-15 — the recipe of pretraining run 9, whose
curves held up best as a regulariser; pass the flags to turn any of them off:

    --batch_size 64          (upstream 8)      --dice_loss_weight 0      (1.5)
    --epochs 500             (200)             --frame_dropout 0.15      (0.15, pinned)
    --learning_rate 1e-3     (1e-3, pinned)    --body_part_dropout 0.1   (0.1, pinned)
    velocity off             (on, unswitchable) --attn_dropout 0.1       (0.1, pinned)
    --fps-aug on, --tempo-stretch on  (ours)   early stopping off        (patience 10)

`--fps-aug on` is our frame-rate augmentation, `experiments/fps_augment.py`, not
upstream's `fps_aug`, whose tempo branch labels frames from the wrong instant.
Upstream's stays off, and the label rule is the same either way (see the
`create_bio` shim below). Frame dropout and tempo stretch go through the same
module, so no trick can move a frame against its label.

These flags are ours and are stripped before upstream parses:

    --phrase {glosses,sentence}   what counts as a phrase (default glosses, the
                                  benchmark's definition — see ../benchmark/)
    --dry-run                     build the data, model and one forward pass,
                                  then stop. No optimiser step, no wandb.
    --skip-stats                  skip the data report (it costs ~1 min)
    --eval-split {validation,test,none}
                                  what to score the best checkpoint on when
                                  training ends. Default validation — ablations
                                  must not touch test
    --limit N                     use only the first N annotated clips per split.
                                  Turns a dry run into seconds. Never for a
                                  reported number.

A dry run or any `--limit` run is named `_scratch_*`, so its artefacts are
self-evidently throwaway; a dry run also deletes its own run directory.
    --select-on {mean_mf1s,hm_iou,sign_mf1s,phrase_mf1s}
                                  what the best checkpoint maximises. Default is
                                  the mean of sign and phrase mF1S, over the
                                  levels the run trains and the first validation
                                  set annotates; upstream used hm_iou;
                                  sign_mf1s and phrase_mf1s select on one level
                                  while both are trained. A value whose level is
                                  not among those of that mean is refused.
    --decode {b-honouring,b-ignoring,i-runs-kept}
                                  the decoder of the run (../metrics/decoders.py):
                                  how predicted labels become segments at
                                  validation, so it decides the selection metric
                                  and the checkpoint that is kept. Default
                                  b-honouring. Its name is kept in every
                                  checkpoint of the run, and the scripts that run
                                  when training ends read it there.

`--finetune_from` is upstream's: the model of the run starts from the weights
of a checkpoint. See "Starting from a checkpoint" in [`README.md`](README.md).

`dist` is a link, made here, to the folder `outputs.dist` of the paths file
(`../paths.py`): a run folder is `dist/<run>` relative to `segment-any-sign/`,
here and in upstream's training code, so this script must be run from inside
`segment-any-sign/`. See `link_dist`. The run files of W&B go to the folder
`outputs.wandb`, unless `--wandb_dir` names another; see `set_wandb_dir`.
The whole paths file is read when the run starts: a value that is not a
location stops it there, also in a key this run does not use.

Every run first writes a data report — split sizes, segment counts, label balance
and correctness checks — to `dist/<run>/data_stats.{json,log}`, and attaches its
scalar summary to the W&B run. A run that leaks documents between splits aborts
before training rather than producing a number nobody can trust.

It also writes `dist/<run>/run_config.json`: every hyperparameter, the command
as it was typed, every option of this script as it was given, the git commit
and branch and whether the tree had uncommitted changes, the paths file and the
folder of every key in it, and the python/torch/GPU it ran on — enough to
reproduce the run from the checkpoint alone. See `write_run_config`. The
options and the command as typed also go into the config of the W&B run, which
keeps them after scratch has deleted the run folder. Every checkpoint of the run
keeps the whole record under the key `run_config` (`ValidationMetricsModel`);
`python -m experiments.run_record <checkpoint>` prints it (`run_record.py`).

The full metric set from `../metrics/` is logged on **both** train and validation
under matching names, so W&B can overlay the two curves — see
[`validation_metrics.py`](validation_metrics.py).

The budget of a run is `--max-steps` optimiser steps, 5,000 by default for every
dataset (DGS's 500 epochs); a pretraining run on YouTube-SL-25 gives its own
(`pretrain_youtube.slurm`: 40,000). `--epochs` is derived from it.

Validation runs on a step schedule, every `--val-every` steps: by default 1% of
the run, and at least once an epoch. The best checkpoint maximises
`validation_mean_mf1s` — see `--select-on`. A run folder keeps two
checkpoints: `best.ckpt`, written when that metric improves, and `last.ckpt`,
the last validation, written again at every validation (`checkpoints.py`).

When training ends the best checkpoint is scored **on validation**, into
`experiments/predictions/`: one file for each validation set that is a benchmark
dataset (`datasets.BENCHMARK`), `<run>.json` for the Public DGS Corpus and
`<set>_<run>.json` for another, as `signsuisse_<run>.json`. A run that does not
validate on `dgs_corpus` writes no DGS file. Test is reserved for the one model finally reported:
`--eval-split test` writes to `benchmark/predictions/` instead, for every benchmark
set of the list. **Test runs once**, after training, on
that checkpoint — through `benchmark/`, so the number lands on the same protocol
as every row of the benchmark table. Results go to `dist/<run>/test_results.log`.

    conda activate sas
    python experiments/train.py --dry-run --device cpu --no_wandb

Note upstream's `--max_time` defaults to **30 minutes**, which will silently cut
a real run short; pass it explicitly.
"""

from __future__ import annotations

import argparse
import builtins
import functools
import json
import math
import os
import shlex
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths

#: Each value of `--select-on`: the metric the best checkpoint maximises, and the
#: levels it needs, which must be among those the mean mF1S of the first
#: validation set runs over (trained by the run, annotated by the set).
#: `validation_hm_iou` is logged inside upstream's `validation_step`, which
#: ValidationMetricsModel overrides and never calls, so ours is monitored instead.
SELECTION = {"mean_mf1s": ("validation_mean_mf1s", ()),
             "hm_iou": ("validation_hm_iou_ours", ("sign", "sentence")),
             "sign_mf1s": ("validation_sign_mf1s", ("sign",)),
             "phrase_mf1s": ("validation_phrase_mf1s", ("sentence",))}


def project_parser() -> argparse.ArgumentParser:
    """The options of this script, which upstream does not know.

    `main()` takes them out of the command line before upstream's `args.py`
    parses the rest. Each option is one `add_argument` here, and nowhere else.
    """
    from metrics import decoder_names, decoders_help

    ours = argparse.ArgumentParser(add_help=False)
    ours.add_argument("--phrase", default="glosses", choices=["glosses", "sentence"])
    ours.add_argument("--dry-run", action="store_true")
    ours.add_argument("--skip-stats", action="store_true")
    ours.add_argument("--eval-split", default="validation",
                      choices=["validation", "test", "none"],
                      help="what to evaluate the best checkpoint on when training "
                           "ends. Default validation: ablations must not touch "
                           "test, or repeated looks leak it into model selection. "
                           "Use test only for the model you finally report")
    ours.add_argument("--note", default="",
                      help="one line on what this run changes. Goes in the "
                           "`change` column of the row added to the YouTube "
                           "pretraining table when the run finishes")
    ours.add_argument("--limit", type=int, default=None)
    ours.add_argument("--velocity", choices=["on", "off"], default="off",
                      help="append fps-normalised velocity features (3->6 dims). "
                           "Upstream declares --velocity as store_true with "
                           "default True, so it cannot be disabled there at all")
    ours.add_argument("--sampling", choices=["frame", "video"], default="frame",
                      help="frame (default): a video is drawn in proportion to "
                           "its length, so every frame is equally likely. video: "
                           "upstream's behaviour, one window per video per epoch "
                           "regardless of length, which oversamples short videos "
                           "by orders of magnitude per frame")
    ours.add_argument("--val-every", type=int, default=None,
                      help="log all train and validation metrics every N steps. "
                           "Default: 1%% of the run, capped at one epoch so a "
                           "small dataset still gets an evaluation every epoch")
    ours.add_argument("--val-datasets", default=None,
                      help="comma-separated datasets to validate on. The FIRST is "
                           "in-domain and supplies the selection metric; the rest "
                           "are logged for information. Each must annotate a level "
                           "the run trains. Defaults to --datasets")
    ours.add_argument("--max-steps", type=int, default=None,
                      help="total optimiser steps, the unit that compares across "
                           "datasets — DGS gives 10 steps/epoch, YouTube ~600, so "
                           "'epochs' means nothing between them. --epochs is "
                           "derived from this so OneCycle spans exactly the run. "
                           "Default 5,000 for every dataset (which is DGS's 500 "
                           "epochs); a pretraining run on youtube_25 gives its "
                           "own, as pretrain_youtube.slurm does (40,000)")
    ours.add_argument("--early-stop", choices=["on", "off"], default="off",
                      help="stop when the selection metric plateaus. Off by "
                           "default: OneCycle anneals over --epochs, so stopping "
                           "early leaves the schedule near peak LR and never "
                           "visits its low-LR phase")
    ours.add_argument("--fps-aug", choices=["on", "off"], default="on",
                      help="resample each training window to a rate drawn "
                           "around 30 fps within 20-60, always num_frames long, "
                           "every frame equally likely to be seen. Ours, in "
                           "experiments/fps_augment.py; upstream's is never used. "
                           "On by default since 2026-09-15")
    ours.add_argument("--tempo-stretch", choices=["on", "off"], default="on",
                      help="upstream's tempo stretch with correct labels: in 5%% "
                           "of training windows the timestamps are rescaled to "
                           "run at 24, 30 or 60 fps. Only the clock RoPE reads "
                           "changes; poses and labels keep their real times. "
                           "Works with or without --fps-aug. On by default since "
                           "2026-09-15")
    ours.add_argument("--class-weights", default="auto",
                      help="loss class weighting. auto (default) = 2023's inverse "
                           "class frequency when dice is off, unweighted when it "
                           "is on, so the loss is always one model's or the "
                           "other's and never a hybrid. 'inverse-b' weights only "
                           "B, the boundary class, by inverse frequency and "
                           "leaves O and I flat — for a corpus too imbalanced "
                           "for inverse weighting to be safe on those two. An "
                           "explicit 'O,B,I' triple sets the weights by hand, "
                           "e.g. '2,20,1'")
    ours.add_argument("--select-on", default="mean_mf1s", choices=list(SELECTION),
                      help="checkpoint selection metric (default mean_mf1s: the "
                           "mean of mF1S over the levels the run trains and the "
                           "first validation set annotates; hm_iou is upstream's, "
                           "and needs both heads; sign_mf1s and phrase_mf1s "
                           "select on one level while both are trained)")
    ours.add_argument("--decode", default=None, choices=decoder_names(aliases=True),
                      help=f"the decoder of the run: how predicted labels become "
                           f"segments at validation, and so what the selection "
                           f"metric is computed on ({decoders_help()}). Default "
                           f"b-honouring. The name is kept in the checkpoint, where "
                           f"predict_2026.py, eval_youtube.py and "
                           f"plot_segmentation.py read it")
    ours.add_argument("--num-workers", type=int, default=None,
                      help="dataloader workers (upstream hardcodes 8). Default "
                           "is min(32, CPUs allocated to this job): reading is "
                           "the bottleneck, not compute")
    ours.add_argument("--accumulate", type=int, default=1,
                      help="gradient accumulation steps. Multiplies the effective "
                           "batch without touching activation memory, which is "
                           "what caps batch_size: peak was 53 GB of 85 GB at "
                           "batch 64, so 128 would not fit. Note a step becomes "
                           "N optimiser-free forwards, so --max-steps counts "
                           "optimiser steps and the run gets N times longer")
    ours.add_argument("--sample-schedule", choices=["off", "linear", "cosine"],
                      default="off",
                      help="decay the sampling weight of videos whose subtitle "
                           "timings fail DEV_FILTER, from full to a quarter over "
                           "the run. Needs --sampling frame. Off by default: it "
                           "changes what the model sees, so it belongs in its own "
                           "run")
    ours.add_argument("--dev-filter", choices=["on", "off"], default="off",
                      help="validate YouTube on the videos whose subtitle "
                           "timings survive DEV_FILTER (82 of 167, 46 of 56 sign "
                           "languages) rather than all 167. Checkpoint selection "
                           "follows the same set. Off by default: selection stays "
                           "on raw dev, and the filtered score is reported after "
                           "training by eval_youtube.py for information")
    ours.add_argument("--grad-clip", type=float, default=0.0, metavar="NORM",
                      help="clip the gradient to this L2 NORM (0 = off). This "
                           "rescales the whole gradient vector when its norm "
                           "exceeds NORM; it does not clamp individual elements. "
                           "Pick it from the logged grad/norm: a value below the "
                           "typical norm rescales every step and is just a "
                           "learning-rate cut")
    ours.add_argument("--grad-log-every", type=int, default=1, metavar="N",
                      help="log gradient norms every N optimiser steps (0 = off)")
    ours.add_argument("--weights-from", default=None, metavar="DATASET",
                      help="measure class weights on this dataset instead of the "
                           "one being trained on. YouTube's own inverse weights "
                           "give O 47x the weight of I and collapse the model "
                           "onto O; DGS is balanced enough for 2023's formula to "
                           "behave, so --weights-from dgs_corpus carries that "
                           "formula over to a corpus it cannot be applied to "
                           "directly")
    ours.add_argument("--levels", default="auto",
                      choices=["auto", "both", "sign", "phrase"],
                      help="which heads carry supervision. auto = the levels "
                           "the training datasets annotate, as their adapters "
                           "say: phrase only for youtube_25 (subtitles are "
                           "phrases and there is no gloss signal), both for "
                           "dgs_corpus. A level left out gets no loss, no "
                           "metrics and no weight in the selection metric")
    return ours


def stripped(names: str) -> str:
    """Comma-separated names, each without the spaces around it."""
    return ",".join(name.strip() for name in names.split(","))


def resolve_options(args, mine, rest, registered) -> argparse.Namespace:
    """Every rule that resolves an option of a run, in the order main() applies them.

    `args` is upstream's namespace and `mine` the options of this script, both resolved
    in place; `rest` the command line upstream parsed; `registered` the datasets. Sets
    the class attributes of `ValidationMetricsModel` that the options decide and prints
    what the rules print (the items of the training set, the class weights). Reads no
    training window, so it runs before `patch_upstream`. Returns what the rest of main()
    reads: the validation sets, the worker budget, the monitored metric, the class
    weighting, the decoder and the adapters of the training datasets.
    """
    from experiments import dgs_dataset
    from experiments.validation_metrics import LEVELS as OUR_NAME
    from experiments.validation_metrics import ValidationMetricsModel

    # The names of --datasets and --val-datasets without the spaces around them, as
    # upstream's build_datasets reads them: once, here, so that every rule below and
    # the record of the run read the names that are trained and validated on.
    args.datasets = stripped(args.datasets)
    if mine.val_datasets:
        mine.val_datasets = stripped(mine.val_datasets)

    # Upstream's args.py prints the parsed Namespace at import — before any of
    # this — so that first line still shows `datasets='all'` and the two
    # /mnt/nas GCS paths it defaults to. Neither is what we read. Correct them
    # here so the value logged to W&B is truthful, then restate the effective
    # configuration below, since the misleading line cannot be unprinted.
    args.phrase = mine.phrase
    args.limit = mine.limit
    if args.datasets == "all":
        # "all" would resolve to whatever happens to be registered; be explicit
        args.datasets = dgs_dataset.DGSCorpusDataset.dataset_name
    # The corpus and the loader of each training dataset, as its adapter declares
    # them (dataset_adapter.py). Recorded, not read here: a corpus is None in a run
    # whose paths file does not name it. A name that is not registered is left out,
    # and refused by upstream where the data is built.
    trained = [registered[name] for name in args.datasets.split(",") if name in registered]
    args.corpus = args.poses = joined([adapter.corpus() for adapter in trained])
    args.data_loader = joined([adapter.data_loader for adapter in trained])

    # A dry run or a --limit run is never a result. Prefix its name so any
    # artefact it leaves is obviously throwaway even months later, and so it can
    # never collide with a real experiment id.
    throwaway = mine.dry_run or mine.limit is not None
    if throwaway:
        args.run_name = f"_scratch_{args.run_name or 'run'}"

    # One identity everywhere: upstream derives both the run directory and the
    # W&B run name from `_dated_run_name(args.run_name)`, so the experiment id
    # that names dist/<id>-<date>/ is the same string shown in W&B and in the
    # tables. The project defaults to this repo rather than upstream's generic
    # "segmentation", so our runs do not land in someone else's project.
    if args.wandb_project == "segmentation":
        args.wandb_project = "segment-any-sign"
    set_wandb_dir(args, rest)

    if args.finetune_from:
        from benchmark.predict_2026 import model_file

        from experiments.run_record import source_of

        args.finetune_source = source_of(model_file(args.finetune_from))

    # Validate on a list of datasets, not one (`patch_upstream` makes their loaders).
    val_names = tuple((mine.val_datasets or args.datasets).split(","))
    ValidationMetricsModel.val_dataset_names = val_names
    args.val_datasets = ",".join(val_names)

    # upstream hardcodes num_workers=8; reading is the bottleneck, so this is
    # the single most valuable knob on a many-core node. Affinity, not
    # os.cpu_count(): under SLURM the latter reports the whole machine, so a
    # 4-CPU allocation on a 128-core node would spawn 32 workers and thrash.
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") \
        else (os.cpu_count() or 8)
    workers = mine.num_workers or max(1, min(32, available))
    # recorded: the worker count changes the draws of the augmentation, and the
    # CPUs of a job are in no other key. It is the budget of workers of the run:
    # each loader gets at most this number. `_with_workers`, and
    # `frame_uniform_loader` for the training loader, cap it at the size of the
    # dataset, and `_split_workers` divides it among the validation sets.
    args.num_workers = workers

    # the model sizes its schedule in optimiser steps, and logs gradient norms this often
    ValidationMetricsModel.accumulate = mine.accumulate
    ValidationMetricsModel.grad_log_every = mine.grad_log_every

    # The levels the training datasets annotate, their adapters' `levels`: YouTube's
    # subtitle cues are translation units, so it supervises phrases only, and the
    # sign head must be left out rather than fed empty labels. With no registered
    # training dataset, `both`: upstream refuses the name where the data is built.
    levels = mine.levels
    if levels == "auto":
        annotated = [level for level in OUR_NAME
                     if any(level in adapter.levels for adapter in trained)]
        levels = OUR_NAME[annotated[0]] if len(annotated) == 1 else "both"
    # the levels `--levels` names, by upstream's names, in the order of `LEVELS`
    ValidationMetricsModel.levels = tuple(level for level in OUR_NAME
                                          if levels in ("both", OUR_NAME[level]))
    args.levels = levels
    # The mean mF1S of a validation set runs over the levels the run trains and
    # the set annotates, the `levels` of its adapter (dataset_adapter.py). A set
    # that annotates none of them would be scored on nothing.
    if unknown := [name for name in val_names if name not in registered]:
        raise SystemExit(f"--val-datasets: no dataset {', '.join(unknown)}; the "
                         f"datasets are {', '.join(sorted(registered))}")
    if registered[val_names[0]].evaluation_only:
        raise SystemExit(f"--val-datasets: {val_names[0]} is for evaluation only and cannot "
                         f"select the checkpoint: name it after the dataset the run trains on")
    ValidationMetricsModel.val_dataset_levels = tuple(
        registered[name].levels for name in val_names)
    for name, annotated in zip(val_names, ValidationMetricsModel.val_dataset_levels):
        if not set(annotated) & set(ValidationMetricsModel.levels):
            raise SystemExit(
                f"--val-datasets: {name} annotates the "
                f"{' and '.join(OUR_NAME[level] for level in annotated)} level, which "
                f"this run does not train (--levels {levels}), so it would be scored "
                f"on nothing. Leave it out of --val-datasets.")
    args.dev_filter = mine.dev_filter
    args.sample_schedule = mine.sample_schedule
    monitor, needs = SELECTION[mine.select_on]
    averaged = set(ValidationMetricsModel.levels) & set(ValidationMetricsModel.val_dataset_levels[0])
    if missing := [OUR_NAME[level] for level in needs if level not in averaged]:
        raise SystemExit(
            f"--select-on {mine.select_on} needs the {' and '.join(missing)} level, which is "
            f"not among those the run trains (--levels {levels}) and {val_names[0]}, the "
            f"first validation set, annotates. Choose another --select-on.")
    if mine.max_steps is None:
        # One default for every dataset: DGS's 500 epochs. The pretraining job on
        # YouTube passes its own budget (pretrain_youtube.slurm). See README.md.
        mine.max_steps = 5000

    # Defaults describe the current recipe, and each is pinned here even where it
    # matches upstream, so an upstream change cannot move it silently. The three
    # dropouts were 0 for the basic baseline and the learning-rate sweep; since
    # 2026-09-15 they are upstream's values, with --fps-aug and --tempo-stretch on
    # — pretraining run 9. Dice stays off. See README.md.
    #
    # Batch 64: measured activations are 0.33 GiB per sample at 1024 frames, so
    # ~36 GiB peak. Fine on an 80GB A100, tight on a 40GB one. It also leaves
    # only ~9 steps/epoch over 586 clips, which is why epochs is 500.
    # lr 1e-3 happens to be upstream's default too, but it is pinned here because
    # the sweep chose it: 3e-4 / 5e-4 / 1e-3 sit within 0.007 mean mF1S of each
    # other, and 1e-3 leads on IoU. Pinning keeps an upstream change from moving
    # it silently. See README.md.
    basic = {"batch_size": 64, "epochs": 500, "learning_rate": 1e-3,
             "dice_loss_weight": 0.0, "frame_dropout": 0.15,
             "body_part_dropout": 0.1, "attn_dropout": 0.1}
    for key, value in basic.items():
        if f"--{key}" not in rest:
            setattr(args, key, value)

    # Budget in steps, not epochs. OneCycle is sized by epochs x steps_per_epoch,
    # so epochs is derived to make the schedule span exactly the requested steps —
    # otherwise a run stops mid-anneal, which is what early stopping used to do.
    if ("--epochs" not in rest and mine.max_steps) or mine.val_every is None:
        clips = dataset_size(args)
        # optimiser steps, not batches: --max-steps counts gradient updates, and
        # with accumulation a batch is no longer an update
        batches_per_epoch = math.ceil(clips / args.batch_size)
        steps_per_epoch = max(1, math.ceil(batches_per_epoch / mine.accumulate))

        if "--epochs" not in rest and mine.max_steps:
            args.epochs = max(1, math.ceil(mine.max_steps / steps_per_epoch))
            print(f"\n{clips:,} training clips / batch {args.batch_size} = "
                  f"{steps_per_epoch:,} steps per epoch"
                  f"  ->  {args.epochs} epochs for ~{mine.max_steps:,} steps")

        # Evaluate 100 times over the run, but never less often than once per
        # epoch: 1% of DGS's 5,000 steps is 50, which would be five epochs.
        if mine.val_every is None:
            mine.val_every = max(1, min(mine.max_steps // 100, steps_per_epoch))

    # as resolved, for run_config.json and W&B: `options` there holds them as given
    args.max_steps, args.val_every = mine.max_steps, mine.val_every

    # sample train metrics ten times per evaluation, so both curves are smooth
    ValidationMetricsModel.metrics_every_n_steps = max(1, mine.val_every // 10)

    # patience tracks the budget rather than being a fixed number of epochs
    if "--patience" not in rest:
        args.patience = max(1, round(0.1 * args.epochs))

    args.velocity = mine.velocity == "on"
    # kept in every checkpoint of the run, where the prediction scripts read it
    ValidationMetricsModel.velocity = args.velocity
    # upstream's fps_aug stays off for good: its tempo branch mislabels frames.
    # `--fps-aug on` selects ours, which the dataset adapters read from here
    args.fps_aug = False
    args.fps_resample = mine.fps_aug == "on"
    args.tempo_stretch = mine.tempo_stretch == "on"

    # Upstream always installs EarlyStopping with `patience`; making patience
    # exceed the epoch budget is how it is disabled without patching the loop.
    if mine.early_stop == "off":
        args.patience = args.epochs + 1

    # 2026 dropped 2023's class weighting when it added the Dice term, so with
    # Dice off the loss would otherwise be a plain unweighted NLL — neither
    # model's. Restore the weighting in that case.
    weighting = mine.class_weights
    if weighting == "auto":
        weighting = "inverse" if args.dice_loss_weight == 0 else "none"
    if weighting not in ("inverse", "inverse-b", "none"):
        # an explicit O,B,I triple. Set by hand when neither scheme lands where
        # the evidence says it should — every automatic rule we have either
        # ignores O or over-weights B on this corpus.
        try:
            o, b, i = (float(x) for x in weighting.split(","))
        except ValueError:
            raise SystemExit(
                f"--class-weights must be auto, inverse, inverse-b, none, or an "
                f"'O,B,I' triple such as '2,20,1'; got {weighting!r}")
        if mine.weights_from:
            raise SystemExit("--weights-from measures weights on a corpus; it "
                             "means nothing beside an explicit --class-weights "
                             "triple. Drop one.")
        ValidationMetricsModel.class_weights = {
            level: [0.0, o, b, i] for level in ValidationMetricsModel.levels}
        print(f"class weights (explicit): O {o:g}  B {b:g}  I {i:g}")
    if weighting in ("inverse", "inverse-b"):
        ValidationMetricsModel.class_weights = inverse_class_weights(
            args, ValidationMetricsModel.levels, scheme=weighting,
            source=mine.weights_from)
    args.class_weighting = weighting
    args.class_weights_from = mine.weights_from or args.datasets.split(",")[0]
    # the weights themselves, by level in upstream's order (UNK, O, B, I), or None
    args.class_weights = ValidationMetricsModel.class_weights

    # The decoder of the run: --decode, else the default, b-honouring. The person
    # who launches the run chooses it; nothing here derives it from the recipe.
    decoder = set_decoder(args, mine.decode)

    return argparse.Namespace(val_names=val_names, workers=workers, monitor=monitor,
                              weighting=weighting, decoder=decoder, trained=trained)


def patch_upstream(mine, val_names, workers) -> dict:
    """The six names of upstream's package that a run replaces in memory, each with its reason.

    `PoseTaggingModel` of upstream's training and of its loader, `get_dataloader` and `pl`
    of its training, and `create_bio` and `open` of `datasets/common.py`. Called after
    `resolve_options`, since the loaders need the validation sets and the worker budget,
    and before any code that the replacements change runs. tests/test_upstream_names.py
    fails when upstream renames one of them, or stops using it where it is replaced.

    Returns `trainer_extra`, what the replaced `pl` adds to the arguments of upstream's
    Trainer; main() adds the callbacks and the plugins of the run to it.
    """
    import sign_language_segmentation.bin as upstream_bin
    import sign_language_segmentation.train as upstream_train

    from experiments.checkpoints import turn_off_save_last
    from experiments.validation_metrics import ValidationMetricsModel

    # Upstream's train() instantiates whatever `PoseTaggingModel` names in its own
    # module namespace, so swapping the symbol there is enough to get the extra
    # metrics without touching upstream code or copying its training loop.
    upstream_train.PoseTaggingModel = ValidationMetricsModel
    # And in upstream's loader, which builds the model of --finetune_from under its own
    # name: with load_from_checkpoint for a .ckpt, from config.json for an export.
    # How to use the option: README.md.
    upstream_bin.PoseTaggingModel = ValidationMetricsModel

    # Validate on a list of datasets, not one. Upstream builds a single DEV
    # loader; wrapping `get_dataloader` turns that call into one loader per named
    # dataset, which Lightning accepts as a list and reports with a
    # `dataloader_idx` the model maps back to a name.
    _get_dataloader = upstream_train.get_dataloader

    def get_dataloader_multi(split, dataset_names, args, **kwargs):
        if str(split) == "dev":
            # The worker count applies here too: validation reads *whole* videos,
            # 167 of them per pass, so it is the most IO-bound part of the run.
            # These loaders run inside one validation pass, so they share the one
            # budget rather than each taking it.
            built = [_get_dataloader(split, name, args, **kwargs)
                     for name in val_names]
            shares = _split_workers([loader.dataset for loader in built], workers)
            return [_report_workers(_with_workers(loader, share), f"dev/{name}")
                    for loader, share, name in zip(built, shares, val_names)]
        loader = _get_dataloader(split, dataset_names, args, **kwargs)
        if str(split) == "train" and mine.sampling == "frame":
            return _report_workers(frame_uniform_loader(loader, workers),
                                   f"train/{dataset_names}")
        return _report_workers(_with_workers(loader, workers), f"{split}/{dataset_names}")
    upstream_train.get_dataloader = get_dataloader_multi

    # Validate on a step schedule, not an epoch one. `check_val_every_n_epoch=None`
    # is what lets `val_check_interval` count steps *across* epoch boundaries —
    # without it Lightning requires the interval to fit inside one epoch, which
    # 100 steps does not on DGS (10 steps per epoch). Wrapped in a shim rather
    # than mutating the pytorch_lightning module itself.
    class _TrainerShim:
        def __init__(self, module, extra):
            self._module, self._extra = module, extra

        def __getattr__(self, name):
            return getattr(self._module, name)

        def Trainer(self, *args, **kwargs):
            # last.ckpt is written by the callback of last_checkpoint, at every
            # validation; upstream's own last.ckpt, a copy of best.ckpt, is turned off
            turn_off_save_last(kwargs.get("callbacks") or [])
            merged = {**kwargs, **self._extra}
            # callbacks are *added* to upstream's, never substituted for them:
            # replacing the list would drop ModelCheckpoint and EarlyStopping
            extra_callbacks = self._extra.get("callbacks") or []
            if extra_callbacks:
                merged["callbacks"] = list(kwargs.get("callbacks") or []) + \
                    list(extra_callbacks)
            # the same for plugins; one may be given alone, not in a list
            upstream_plugins = kwargs.get("plugins") or []
            if not isinstance(upstream_plugins, (list, tuple)):
                upstream_plugins = [upstream_plugins]
            merged["plugins"] = list(upstream_plugins) + list(self._extra.get("plugins") or [])
            return self._module.Trainer(*args, **merged)

    # Everything the user sets is in *gradient* steps. Lightning's
    # `val_check_interval` is the one exception: it counts training batches
    # (`total_batch_idx`), so under accumulation it must be scaled or validation
    # would fire every `val_every / accumulate` gradient steps. `global_step`,
    # which drives checkpointing, early stopping and `metrics_every_n_steps`,
    # already counts optimiser steps, and OneCycle is sized in them too.
    # `--val-every` is resolved by now. The dict is captured by reference: main()
    # adds the callbacks and the plugins of the run to it.
    trainer_extra = {"val_check_interval": mine.val_every * mine.accumulate,
                     "check_val_every_n_epoch": None,
                     "accumulate_grad_batches": mine.accumulate,
                     "gradient_clip_val": mine.grad_clip or None}
    upstream_train.pl = _TrainerShim(upstream_train.pl, trainer_extra)

    # `fps_aug` upstream controls *two* things: the resampling, and which label
    # builder runs (`create_bio_from_times` when on, `create_bio` when off).
    # Turning augmentation off would therefore silently change the gold, and
    # disagree with the timestamp-based gold `benchmark/predict_2026.py`
    # builds at eval. Make the label rule the same either way, so the flag means
    # only what its name says.
    import numpy as np

    from sign_language_segmentation.datasets import common as _common
    from sign_language_segmentation.utils.bio import create_bio_from_times

    def _create_bio_from_times_shim(annotations, num_frames, fps):
        times_ms = np.arange(num_frames, dtype=np.float32) / fps * 1000
        return create_bio_from_times(annotations, times_ms)

    _common.create_bio = _create_bio_from_times_shim

    # Pose windows are read one frame at a time, and Python's default 8 KB
    # buffer turns that into a syscall per frame. On the network share each
    # costs a round trip, so a 1024-frame window took 0.33 s to move 6.8 MB —
    # twenty times slower than the share's 392 MB/s. A 4 MB buffer coalesces
    # them: 0.33 s -> 0.031 s, measured. `open` is resolved from module globals
    # before builtins, so binding it here reaches every read in that module and
    # nothing else.
    _common.open = functools.partial(builtins.open, buffering=4 * 1024 * 1024)

    return trainer_extra


def main() -> None:
    # Take our flags out of argv first: upstream's args.py calls parse_args() at
    # import time and rejects anything it does not know.
    mine, rest = project_parser().parse_known_args()
    # the options as given, for run_config.json: below, `mine` is resolved in place
    given = argparse.Namespace(**vars(mine))
    sys.argv = [sys.argv[0]] + rest

    # register every dataset before anything asks the registry for one; imported here,
    # since the adapters import torch and this module imports without it
    from experiments.dataset_adapter import figure_sets, registry

    registered = registry()

    from sign_language_segmentation.args import args

    # After the arguments, so that --help needs no location, and before any
    # work: every value of the paths file must be a location, also in a key
    # this run does not use, because run_config.json records them all, and
    # `write_run_config` runs only after the class weights and the data report.
    paths.describe()

    # before anything that writes below dist/
    link_dist()

    # Every option of the run first, then the names of upstream's package a run
    # replaces: the option rules build the item lists of the training datasets and
    # count their labels from the spans, and run no code the replacements change.
    resolved = resolve_options(args, mine, rest, registered)
    trainer_extra = patch_upstream(mine, resolved.val_names, resolved.workers)
    val_names, monitor, trained = resolved.val_names, resolved.monitor, resolved.trained

    from experiments.checkpoints import WholeFileCheckpointIO, last_checkpoint
    from experiments.validation_metrics import ValidationMetricsModel
    from sign_language_segmentation.train import _dated_run_name, train

    report_effective_config(args, mine, _dated_run_name(args.run_name))
    # said once, after the configuration it is about; it changes and stops nothing
    if warning := decoder_warning(resolved.weighting, resolved.decoder.name):
        print(warning)

    run_dir = Path("dist") / _dated_run_name(args.run_name)

    # Upstream names the directory `<run_name>-<YYYY.MM.DD>`, so a second run with
    # the same id on the same day lands in it — and Lightning writes best-v1.ckpt
    # beside the first run's best.ckpt rather than overwriting, silently mixing
    # two models in one directory. Refuse instead: one id, one run, one directory.
    if not mine.dry_run and list(run_dir.glob("*.ckpt")):
        raise SystemExit(
            f"{run_dir} already holds checkpoints. Give --run_name a new "
            f"experiment id (<NN>_<slug>) rather than reusing this one.")
    # the data report describes the full corpus, so it is meaningless under --limit.
    # data_stats reads one corpus directly, so it describes a run that trains on a
    # corpus whose adapter says so (`data_report`); for any other run it would print
    # numbers from a corpus not being used
    if (not mine.skip_stats and mine.limit is None
            and any(adapter.data_report for adapter in trained)):
        report = write_data_report(run_dir, phrase=mine.phrase)
        # flat scalars ride along into W&B via upstream's log_hyperparams
        for split, s in report["splits"].items():
            for key in ("documents", "videos", "hours", "signs", "phrases",
                        "unannotated_videos"):
                setattr(args, f"data_{split}_{key}", s[key])

    if mine.dry_run:
        existed = run_dir.exists()
        try:
            dry_run(args)
        finally:
            # leave nothing behind: a dry run proves the wiring, it is not a result
            if not existed and run_dir.exists():
                shutil.rmtree(run_dir, ignore_errors=True)
                print(f"cleaned up {run_dir}")
        return

    print(f"  selection    {monitor} (max)\n")

    link_slurm_log(run_dir)
    record = write_run_config(run_dir, args, given, monitor)
    # W&B keeps the record once scratch has deleted the run folder (after 30
    # days): upstream gives W&B `vars(args)` as the config of the run. Set after
    # the file is written, so that "args" there does not hold them twice.
    args.options = record["options"]
    args.command_as_typed = record["command_as_typed"]
    # and every checkpoint of the run keeps the record (`on_save_checkpoint`)
    ValidationMetricsModel.run_config = record

    # panels follow the *running best* model: redrawn only when `monitor`
    # improves, which is the same test ModelCheckpoint applies, so the figure in
    # W&B always belongs to the checkpoint on disk
    # last.ckpt, the last validation, written again at each (checkpoints.py)
    callbacks = [last_checkpoint(run_dir)]
    if not args.no_wandb:
        from experiments.plot_callback import SegmentationPlotCallback
        callbacks.append(SegmentationPlotCallback(run_dir, figure_sets(val_names), monitor,
                                                  phrase=mine.phrase))
    if mine.sample_schedule != "off":
        from experiments.sample_schedule import SampleScheduleCallback
        callbacks.append(SampleScheduleCallback(mine.max_steps,
                                                shape=mine.sample_schedule))
    trainer_extra["callbacks"] = callbacks
    # every checkpoint, best.ckpt and last.ckpt, written whole (checkpoints.py)
    trainer_extra["plugins"] = [WholeFileCheckpointIO()]

    # train() takes monitor_metric, so both ModelCheckpoint and EarlyStopping
    # follow it without patching anything
    train(monitor_metric=monitor)

    if mine.eval_split != "none":
        evaluate_best_checkpoint(run_dir, phrase=mine.phrase,
                                 split=mine.eval_split,
                                 val_datasets=args.val_datasets,
                                 plot_device="cuda" if str(args.device) in
                                 ("gpu", "cuda") else "cpu",
                                 note=mine.note)


def _with_workers(loader, workers: int | None):
    """Rebuild a DataLoader with a different worker count.

    Upstream hardcodes `num_workers=8` inside its factory, and a DataLoader's
    worker count cannot be changed after construction, so the loader is rebuilt
    around the same dataset. Everything else is copied from the original.
    """
    from torch.utils.data import DataLoader

    # never more workers than there are items to load: the DGS dev set is 12
    # clips, and 32 workers there would leave 20 processes holding memory and
    # doing nothing for the life of the run
    workers = min(workers or 0, len(loader.dataset))
    if not workers or workers == loader.num_workers:
        return loader
    # persistence and prefetching are copied from the loader upstream built, so
    # raising the worker count changes only the worker count
    persistent = bool(getattr(loader, "persistent_workers", False)) and workers > 0
    return DataLoader(loader.dataset, batch_size=loader.batch_size,
                      sampler=loader.sampler, collate_fn=loader.collate_fn,
                      num_workers=workers, persistent_workers=persistent,
                      prefetch_factor=getattr(loader, "prefetch_factor", 4),
                      pin_memory=getattr(loader, "pin_memory", True))


def _dataset_frames(dataset) -> float:
    """Total frames behind a loader, the honest measure of how much it must read."""
    from torch.utils.data import ConcatDataset

    if isinstance(dataset, ConcatDataset):
        return sum(_dataset_frames(part) for part in dataset.datasets)
    items = getattr(dataset, "items", None)
    if not items:
        return float(len(dataset))
    return float(sum(item.get("total_frames", 1) for item in items))


def _split_workers(datasets, budget: int) -> list[int]:
    """Divide one worker budget across loaders that run at the same time.

    The validation sets are iterated back to back inside one validation pass, so
    their workers coexist; handing each the full budget would oversubscribe the
    CPUs. The split is by **frames**, since reading is what workers do and a
    corpus of few long videos costs as much as one of many short ones.

    Two guards. Every set gets at least half of an equal share, so a small set is
    never left to serialise behind one worker — with the 32-CPU budget and two
    dev sets that floor is 8. And no set gets more workers than it has clips.

    On our sets: YouTube dev holds 85% of the frames and DGS 15%, so frames alone
    would give 27 and 5; the floor lifts DGS to 8 and YouTube takes 24.

    One case does not fit the budget: every loader keeps at least one worker,
    since zero means loading synchronously in the main process. So a budget
    smaller than the number of loaders returns one each and oversubscribes by the
    difference. That needs an allocation of one or two CPUs to happen.
    """
    n = len(datasets)
    if n == 0 or budget <= 0:
        return [0] * n
    if n == 1:
        return [min(budget, max(1, len(datasets[0])))]

    caps = [max(1, len(d)) for d in datasets]
    floor = max(1, budget // (2 * n))
    weights = [_dataset_frames(d) for d in datasets]
    total = sum(weights) or 1.0

    share = [min(caps[i], max(floor, round(budget * weights[i] / total)))
             for i in range(n)]
    # Rounding and the floor together can overshoot the budget. Settle it on the
    # set that currently holds the most workers, where one either way changes the
    # least in relative terms — taking it from the smallest set instead would
    # just undo the floor that was the point.
    while sum(share) > budget:
        i = max(range(n), key=lambda j: share[j])
        if share[i] <= 1:
            break
        share[i] -= 1
    while sum(share) < budget:
        candidates = [j for j in range(n) if share[j] < caps[j]]
        if not candidates:
            break
        share[max(candidates, key=lambda j: weights[j])] += 1
    return share


def _report_workers(loader, label: str):
    """Say how many workers each loader got, so the count is never a guess."""
    print(f"  loader {label:<28} {len(loader.dataset):>6,} clips  "
          f"{loader.num_workers:>2} workers")
    return loader


def frame_uniform_loader(loader, workers: int | None = None):
    """Redraw the training loader so each *frame* is equally likely to be seen.

    Upstream shuffles the clip list, so one 1024-frame window is drawn per video
    per epoch whatever its length — a 90-minute video and a 30-second one
    contribute equally, which oversamples short videos enormously per frame.
    Weighting each video by its frame count fixes that. Sampling is with
    replacement, and the number of draws per epoch is unchanged, so steps per
    epoch and the schedule derived from them stay the same.
    """
    from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

    def lengths(dataset):
        if isinstance(dataset, ConcatDataset):
            return [n for part in dataset.datasets for n in lengths(part)]
        if getattr(dataset, "fps_resample", False):
            # tiles, not random starts: the weight is num_frames / E[1/tiles],
            # on the same scale as a frame count — see fps_augment.py
            from experiments.fps_augment import sampling_weights
            return sampling_weights([item["total_frames"] for item in dataset.items],
                                    [item["fps"] for item in dataset.items],
                                    dataset.num_frames).tolist()
        return [float(item["total_frames"]) for item in dataset.items]

    weights = lengths(loader.dataset)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights),
                                    replacement=True)
    print(f"  frame-uniform sampling over {len(weights):,} videos "
          f"(weights {min(weights):,.0f}-{max(weights):,.0f})")
    return DataLoader(loader.dataset, batch_size=loader.batch_size,
                      sampler=sampler, collate_fn=loader.collate_fn,
                      # capped like _with_workers: --limit can leave fewer clips
                      # than workers
                      num_workers=min(workers or loader.num_workers,
                                      len(loader.dataset)),
                      persistent_workers=loader.persistent_workers,
                      prefetch_factor=loader.prefetch_factor,
                      pin_memory=loader.pin_memory)


def dataset_size(args) -> int:
    """Number of training clips, for turning a step budget into epochs."""
    from sign_language_segmentation.datasets.common import Split, build_datasets

    return len(build_datasets(names=args.datasets, split=Split.TRAIN, args=args,
                              num_frames=args.num_frames, velocity=args.velocity,
                              fps_aug=args.fps_aug, frame_dropout=0.0,
                              body_part_dropout=0.0))


#: With `--class-weights inverse-b`, how much more an I frame is worth than an O
#: frame. At 1.0 the two are equal, so B and I keep exactly the relationship the
#: corpus gives them and the only change from inverse weighting is that O is
#: brought down from its own inverse-frequency value. That value is what breaks a
#: YouTube run: at 2% O it is 47, and the model then calls 78% of frames O.
IO_RATIO = 1.0


def inverse_class_weights(args, levels, cache_dir: Path = None,
                          scheme: str = "inverse", source: str = None) -> dict:
    """2023's per-level inverse class frequency, counted over the whole corpus.

    v2023 counted classes over the entire training set and used `total / count[i]`
    as each class's weight. This does the same, exactly: every training clip, not
    a sample of random windows. It used to draw 50 windows, which put the phrase B
    rate anywhere between 0.32% and 0.51% run to run — weights of 315 against 195
    for one corpus.

    Counted from the spans arithmetically rather than by decoding poses: a segment
    contributes one B and `length - 1` I frames, and everything else is O. That is
    the same label rule `create_bio_from_times` applies to within a frame, and it
    turns an hour of decoding into a second of counting.

    With frame-uniform sampling every frame is equally likely to be drawn, so the
    corpus distribution is exactly what training windows converge to.

    `source` measures on a different corpus than the one being trained on. That
    is not a hack for its own sake: 2023's formula needs a corpus where O is
    common, and YouTube's 2% O breaks it, while DGS's 57% O is exactly the
    balance the formula was written against. The weights carried over are then
    deterministic and use 2023's rule unchanged.

    The source must annotate every level in `levels`: a level without a span there has no
    B and no I to measure, and the run stops with an error that says what to do. That is
    checked before the cache is read.

    Cached in the folder `outputs.cache` of the paths file, keyed by dataset,
    level set, phrase definition and the clip list itself, so a changed split
    can never silently reuse old weights.

    Two schemes. `inverse` is 2023's, `total / count` for every class. `inverse-b`
    keeps the corpus relationship between B and I — `count_I / count_B`, which is
    what inverse frequency gives those two — and only pulls O down, to
    `IO_RATIO` against I's 1.

    Use `inverse-b` when O is rare. Inverse weighting equalises the three classes'
    contribution to the loss, which is harmless on DGS (57% O, so O and I both
    land near 1.9 and only B is boosted) and destroys a YouTube run: at 2% O it
    gives O a weight of 47 against I's 1. Measured on a run: the model called
    78% of dev frames O where the gold on those clips is 14%, and phrase IoU
    was 0.002 against the 0.85 the same setup reaches without it.

    Returns one weight per BIO class in upstream's order (UNK, O, B, I). UNK gets
    0: it marks padding, which the loss masks out anyway.
    """
    import hashlib

    from metrics import LEVELS

    from sign_language_segmentation.datasets.common import (DATASET_REGISTRY,
                                                            Split)
    from sign_language_segmentation.utils.bio import BIO

    name = source or args.datasets.split(",")[0]
    dataset = DATASET_REGISTRY[name].from_args(
        Split.TRAIN, args, num_frames=args.num_frames, velocity=args.velocity,
        fps_aug=False, frame_dropout=0.0, body_part_dropout=0.0)
    spans_for = {"sign": "glosses", "sentence": "sentences"}
    for level in levels:
        if not any(item[spans_for[level]] for item in dataset.items):
            chosen = "--weights-from" if source else "the first of --datasets"
            raise SystemExit(
                f"{name}, the dataset the class weights are measured on ({chosen}), has no "
                f"{LEVELS[level]} span, and this run trains the {LEVELS[level]} level. Measure "
                f"them on a dataset that annotates it, with --weights-from, or give them as an "
                f"'O,B,I' triple, with --class-weights, such as '2,20,1'.")

    signature = hashlib.sha256(
        repr([(item["id"], item["total_frames"], len(item["glosses"]),
               len(item["sentences"])) for item in dataset.items]
             + [name, tuple(levels), getattr(args, "phrase", ""), scheme,
                IO_RATIO]
             ).encode()).hexdigest()[:16]
    def warn_if_o_dominates(weights: dict) -> None:
        """The trap that cost one run: inverse weighting on a corpus with little
        O pushes the model to predict O everywhere. Checked on the weights
        themselves, not while counting, so a cached read is guarded too — the
        cache persists, so a warning that only fired on a miss would never fire
        again."""
        for level, w in weights.items():
            if scheme != "inverse":
                return
            if w[BIO["O"]] > 10 * max(w[BIO["I"]], 1e-9):
                print(f"  WARNING {name}/{level}: inverse weighting gives O "
                      f"{w[BIO['O']] / w[BIO['I']]:.0f}x the weight of I. This "
                      f"collapses the model onto O. Use --class-weights "
                      f"inverse-b, or --weights-from a corpus with more O.")

    cache_dir = Path(cache_dir) if cache_dir else paths.output("cache")
    cache_path = cache_dir / f"class_weights_{name}_{scheme}_{signature}.json"
    if cache_path.exists():
        weights = json.loads(cache_path.read_text())
        print(f"class weights from cache {cache_path.name}: "
              + "  ".join(f"{level} B {weights[level][BIO['B']]:.1f}"
                          for level in weights))
        warn_if_o_dominates(weights)
        return weights

    weights = {}
    for level in levels:
        b = i = total = 0
        for item in dataset.items:
            frames = int(item["total_frames"])
            total += frames
            for span in item[spans_for[level]]:
                # milliseconds in, frames out; a one-frame span is B alone
                length = max(1, round((span["end"] - span["start"])
                                      / 1000 * item["fps"]))
                b += 1
                i += length - 1
        o = max(0, total - b - i)
        if o == 0:
            # spans covering every frame would give O a weight of 0 under
            # `inverse`, silently removing the class from the loss
            print(f"  WARNING {name}/{level}: no O frames at all — spans cover "
                  f"the whole corpus, or they overlap enough to look like it")
        counts = {BIO["O"]: o, BIO["B"]: b, BIO["I"]: i}
        if scheme == "inverse-b":
            # B by inverse frequency, anchored so I would be 1; O and I by hand
            by_class = {BIO["O"]: 1.0, BIO["I"]: IO_RATIO,
                        BIO["B"]: (i / b) if b else 1.0}
        else:
            by_class = {index: (total / counts[index]) if counts[index] else 0.0
                        for index in counts}
        weights[level] = [0.0 if key == "UNK" else by_class[index]
                          for key, index in BIO.items()]
        print(f"class weights {name}/{level} over {total:,} frames: "
              + "  ".join(f"{key} {counts[index] / max(total, 1):.4%} -> "
                          f"{weights[level][index]:.1f}"
                          for key, index in BIO.items() if key != "UNK"))

    warn_if_o_dominates(weights)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(weights))
    print(f"cached to {cache_path}")
    return weights


def set_decoder(args, given: str | None):
    """Give the run its decoder, in the three places that must agree, and return it.

    `given` is the value of `--decode`, by its name of today or an earlier one,
    or None when the option was not given: then the default
    (`metrics.choose_decoder`).

      * `ValidationMetricsModel.decoder`: validation decodes with it, so the
        selection metric and the checkpoint that is kept follow it;
      * a model built after this keeps the name as the hyperparameter `decode`,
        and Lightning writes it into every checkpoint of the run;
      * `args.decode`: the name goes into run_config.json and W&B.
    """
    from metrics import choose_decoder

    from experiments.validation_metrics import ValidationMetricsModel

    decoder = choose_decoder(given)
    ValidationMetricsModel.decoder = decoder
    args.decode = decoder.name
    return decoder


def decoder_warning(weighting: str, decoder: str) -> str | None:
    """One line for the log when a run without class weights decodes with b-honouring.

    `weighting` is the class weighting after `--class-weights auto` was resolved,
    and `decoder` the name of the decoder of the run. A model trained without
    class weights predicts few B, and `b-honouring` opens a segment only on a B,
    so validation finds few segments and the selection metric says little. The
    line says so and names the option. Nothing else follows from it: the decoder
    stays the one that was chosen, and the run goes on. None in every other case.
    """
    if weighting != "none" or decoder != "b-honouring":
        return None
    return ("warning: this run trains without class weights and decodes with "
            "b-honouring, which opens a segment only on a B. A model trained "
            "without class weights predicts few B, so validation may find few "
            "segments and the selection metric may stay low. --decode b-ignoring "
            "does not read B.")


def report_effective_config(args, mine, run_name: str) -> None:
    """Print what this run will actually use, after every override is applied.

    Upstream's `args.py` prints the parsed Namespace at *import* time — before any
    of our overrides exist — so that first line reports upstream's defaults and is
    actively misleading about what is running. It cannot be suppressed from here,
    so this restates the truth after the fact.
    """
    print("\neffective configuration  (supersedes the `Arguments:` line above,"
          "\n                          which upstream prints before any override)"
          f"\n  data        {args.datasets} via {args.data_loader}"
          f"\n              {args.corpus}"
          f"\n  phrase gold {mine.phrase}"
          f"\n  run/wandb   {run_name}  ->  project {args.wandb_project}"
          f"\n  levels      {args.levels}"
          # --dev-filter is an option of the YouTube validation set only, read by its
          # adapter: said when that set is validated on
          + (("\n  dev set     YouTube filtered by subtitle alignment"
              if mine.dev_filter == "on" else
              "\n  dev set     YouTube raw, unfiltered")
             if "youtube_25" in args.val_datasets else "")
          + (f"\n  sampling    {mine.sample_schedule} decay of noisy videos"
             if mine.sample_schedule != "off" else "")
          + f"\n  validate on {args.val_datasets}  (first is in-domain, selects the checkpoint)"
          + f"\n  training    batch {args.batch_size}"
          + (f" x {mine.accumulate} accumulated = {args.batch_size * mine.accumulate}"
             if mine.accumulate > 1 else "")
          + f"  epochs {args.epochs}  "
          f"patience {args.patience}  lr {args.learning_rate:g}  {args.optimizer}"
          f"\n  regularise  dice {args.dice_loss_weight:g}  "
          f"frame_dropout {args.frame_dropout:g}  "
          f"body_part_dropout {args.body_part_dropout:g}  "
          f"attn_dropout {args.attn_dropout:g}  velocity {args.velocity}"
          f"\n  fps aug     "
          + ("ours, 20-60 fps around 30" if args.fps_resample else "off")
          + f"  tempo stretch {'5% of windows' if args.tempo_stretch else 'off'}"
          + f"  num_frames {args.num_frames}"
          f"\n  sampling    {mine.sampling}-uniform"
          f"\n  gradients   clip {mine.grad_clip or 'off'}"
          f"  norms logged every {mine.grad_log_every or 'never'} steps"
          f"\n  validate    every {mine.val_every} steps"
          f"\n  schedule    ~{mine.max_steps:,} steps = {args.epochs} epochs, early stop "
          f"{'off (OneCycle runs to completion)' if mine.early_stop == 'off' else f'patience {args.patience}'}"
          f"\n  loss        " + {
              "none": "NLL, unweighted",
              "inverse": "NLL + inverse class weights (2023)",
              "inverse-b": f"NLL + inverse B weight, O 1.0 / I {IO_RATIO}",
          }.get(args.class_weighting,
                f"NLL + explicit class weights O,B,I = {args.class_weighting}")
          + (f", measured on {args.class_weights_from}"
             if args.class_weights_from != args.datasets.split(",")[0] else "")
          + f"{'' if args.dice_loss_weight == 0 else f' + dice {args.dice_loss_weight:g}'}"
          + f"\n  decoder     {args.decode}  (labels to segments, at validation "
            "and in the checkpoint)"
          + (f"\n  start from  {args.finetune_source['file']}  (step "
             f"{args.finetune_source['global_step']}), every tensor" if args.finetune_from else "")
          + (f"\n  LIMIT       {args.limit} clips per split — NOT a reportable run"
             if args.limit else ""))


def link_dist(project: Path | None = None) -> Path:
    """Make `dist` in the working directory lead to the folder `outputs.dist`.

    A run folder is `dist/<run>` relative to the working directory, here and in
    upstream's training code, which cannot be given another folder. So `dist`
    is a link to the configured folder, made here when it is missing. Returns
    the configured folder.

    Stops, changing nothing, when the working directory is not `project`
    (`segment-any-sign/` unless given): from the repository root `dist` is the
    tracked folder of the shipped model. Stops too when `dist` exists and leads
    anywhere but the configured folder, because the runs in it would be split
    over two places. A `dist` that already leads there is left as it is, whether
    it is a link or, for `outputs.dist` set to `dist` itself, the folder.
    """
    project = paths.ROOT if project is None else project
    here = Path.cwd()
    if here.resolve() != project.resolve():
        raise SystemExit(
            f"run experiments/train.py from inside {project.name}/, not from {here}: "
            f"a run folder is dist/<run> relative to the working directory.")

    target = paths.output("dist")
    link = Path("dist")

    def leads_to_target() -> bool:
        return link.exists() and link.resolve() == target.resolve()

    if leads_to_target():
        return target
    if not os.path.lexists(link):
        try:
            os.symlink(target, link)
            return target
        except FileExistsError:
            # another job made it at the same moment: look at what it made
            if leads_to_target():
                return target

    what = (f"a link to {os.readlink(link)}" if link.is_symlink()
            else "a folder" if link.is_dir() else "a file")
    raise SystemExit(
        f"{here / link} is {what}, but outputs.dist is {target} in "
        f"{paths.file_in_use().name}. Move its contents there and remove it, or "
        f"change the key.")


def set_wandb_dir(args, argv: list[str]) -> None:
    """Send the run files of W&B to the folder `outputs.wandb` of the paths file.

    Upstream's default for `--wandb_dir` is the working directory. W&B makes
    its own `wandb` folder inside the folder it is given, so the files end up in
    `<outputs.wandb>/wandb/`. The folder is created here, because W&B falls back
    to a temporary folder, without failing, when it cannot write to the one it
    was given.

    A `--wandb_dir` on the command line (`argv`) is kept, and under
    `--no_wandb` no location is asked for and no folder is made.
    """
    if args.no_wandb:
        return
    for argument in argv:
        option = argument.split("=", 1)[0]
        # argparse takes any prefix that fits one option only: --wandb_d is enough
        if len(option) > len("--wandb_") and "--wandb_dir".startswith(option):
            return
    args.wandb_dir = str(paths.output("wandb"))


def link_slurm_log(run_dir: Path) -> None:
    """Symlink this job's SLURM log into the run directory.

    The log lands under a job id and the run directory under a date, so the two
    are otherwise only connected through squeue — which forgets. The path comes
    from `scontrol`, not from reconstructing the `--output` pattern, so changing
    that pattern cannot silently produce a dangling link.

    Best effort: no SLURM, no scontrol, or an unreadable answer all just mean no
    link. A missing convenience must never stop a run that is ready to train.

    Also prints `slurm_log_warning` when the log is not in the folder
    `outputs.slurm` of the paths file: SLURM takes its log folder from the
    `#SBATCH --output` line of the job script, so the two can disagree.
    """
    import subprocess

    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return
    try:
        out = subprocess.check_output(["scontrol", "show", "job", job], text=True,
                                      stderr=subprocess.DEVNULL, timeout=30)
        path = next(field.split("=", 1)[1] for line in out.splitlines()
                    for field in line.split() if field.startswith("StdOut="))
    except Exception as error:
        print(f"no SLURM log link: {type(error).__name__}: {error}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    link = run_dir / "slurm.out"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(path)
    print(f"linked {link} -> {path}")
    warning = slurm_log_warning(path)
    if warning:
        print(warning)


def slurm_log_warning(log_path: str | Path) -> str | None:
    """One line of warning when the SLURM log is not inside `outputs.slurm`, else None.

    SLURM opens the log before the job script runs and cannot read the paths
    file, so its folder comes from the `#SBATCH --output` line. Changing
    `output_dir` moves the cache, the runs and the W&B files, but not the log;
    this is where that shows. Links are followed on both sides, so two names of
    one folder do not warn.

    Never raises and creates nothing: None too when `outputs.slurm` is not set
    or the paths file cannot be used.
    """
    try:
        configured = paths.lookup("outputs.slurm")
        if configured is None:
            return None
        if Path(log_path).resolve().is_relative_to(Path(configured).resolve()):
            return None
        return (f"WARNING the SLURM log is {log_path}, which is not in outputs.slurm "
                f"({configured} in {paths.file_in_use().name}). SLURM takes the log folder "
                f"from the #SBATCH --output line of the job script, not from the paths "
                f"file: change one of the two so that they agree.")
    except (OSError, RuntimeError, ValueError):
        # a paths file that cannot be used (PathsError is a RuntimeError), or a
        # log path that cannot be followed: no warning, never a stop
        return None


def write_run_config(run_dir: Path, args, mine, monitor: str) -> dict:
    """Record everything needed to reproduce this run, beside its checkpoints.

    Returns the record as it is in the file.

    Every hyperparameter (upstream's and ours), the command line, every option
    of this script, the state of the code, and the software/hardware it ran on.
    A checkpoint whose settings cannot be recovered is not a result.

    The command line twice. "command_as_typed" is the command of the process
    as it was typed (`sys.orig_argv`, interpreter and its options included),
    quoted so that it can be pasted back into a shell, from `segment-any-sign/`
    with the environment of the run active. "command" is the python and the
    part of the line that upstream parsed: the options of this script were
    already taken out of it. "options" holds every option of this script
    (`project_parser`) under its name in the namespace, as it was given or as
    its default, before `main()` resolves any; `mine` is that namespace.
    "args" holds the values as resolved. A run_config.json without "options"
    was written before these were recorded, and its "command" is the only
    command line it has.

    The state of the code comes from `provenance.py`, the same check the SLURM
    log prints. Under "code": "commit" and "branch"; "dirty", true or false, or
    "unknown" when git could not answer; and "uncommitted", the paths
    `git status --porcelain` reported (changes to tracked files, staged or not,
    and untracked files), or null when it failed. Only the paths are kept, not
    their contents. A dirty tree is recorded, not refused.

    A run_config.json without the "dirty" key was written before this was
    recorded, so the absence of the key does not mean a clean tree.

    Under "paths": "file", the paths file that was read, and "locations", the
    folder of every key in it, null for a key that is not set
    (`paths.describe()`). It records where the code was told to read and write;
    nothing is checked on disk. A run_config.json without "paths" was written
    when the folders were constants in the code.
    """
    import platform

    from experiments import provenance

    torch_version = device_name = "unavailable"
    try:
        import torch
        torch_version = torch.__version__
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    config = {
        "run_id": run_dir.name,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable.split("/")[-1], *sys.argv]),
        "command_as_typed": shlex.join(sys.orig_argv),
        "monitor_metric": monitor,
        "ours": {"phrase": mine.phrase, "velocity": mine.velocity,
                 "select_on": mine.select_on, "limit": mine.limit},
        "options": dict(sorted(vars(mine).items())),
        "args": {k: v for k, v in sorted(vars(args).items())},
        "code": provenance.git_state(Path(__file__).resolve().parent),
        "paths": paths.describe(),
        "environment": {"python": platform.python_version(), "torch": torch_version,
                        "host": platform.node(), "gpu": device_name},
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(config, indent=2, default=str)
    (run_dir / "run_config.json").write_text(text)
    print(f"wrote {run_dir}/run_config.json  (commit {provenance.describe(config['code'])})")
    return json.loads(text)


def write_data_report(run_dir: Path, phrase: str) -> dict:
    """Write the data report beside the checkpoints, and abort on leakage."""
    from experiments import data_stats

    report = data_stats.collect(phrase=phrase)
    text = data_stats.format_report(report)
    print(text)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "data_stats.json").write_text(json.dumps(report, indent=2))
    (run_dir / "data_stats.log").write_text(text + "\n")
    print(f"\nwrote {run_dir}/data_stats.json and .log\n")

    if leakage := report["problems"]["leakage"]:
        raise SystemExit(f"ABORT — documents shared between splits: {leakage}")
    return report


def joined(values: list):
    """A value of the record for each training dataset, as one: the value itself for one
    dataset (None stays None), joined with commas for several, None for none."""
    if len(values) == 1:
        return values[0]
    return ",".join(str(value) for value in values) or None


def plot_references(root: Path, datasets) -> list:
    """`--reference` arguments of `plot_segmentation.py` for the sets drawn, `datasets`.

    The reference rows of `plot_segmentation.REFERENCES`, the committed validation
    predictions of the 2023 and the shipped 2026 model, for the sets that have them
    (the Public DGS Corpus). The figures draw validation clips whatever split a run is
    scored on. A missing file drops the row rather than failing the plot.
    """
    from experiments.plot_segmentation import REFERENCES

    out = []
    for dataset in datasets:
        for key, name in REFERENCES.get(dataset, {}).items():
            path = root / name
            if path.exists():
                out += ["--reference", f"{key}={path}"]
    return out


def evaluate_best_checkpoint(run_dir: Path, phrase: str, split: str,
                             val_datasets: str = "dgs_corpus",
                             plot_device: str = "cpu", note: str = "") -> None:
    """Evaluate the best checkpoint, once, through the benchmark's own scripts.

    Shells out to `benchmark/predict_2026.py` and `score.py` rather than
    scoring inline, so a run's number and a table's number come from the same
    code and cannot drift.

    The steps follow the validation sets of the run, `val_datasets`, in their
    order, each scored as its adapter says (`scorer`). Each benchmark dataset,
    whose scorer is `benchmark`, gets a prediction file of `split` and its score.
    The DGS file keeps the name of the run, which the tables and
    `add_result_row.py` read, and only DGS has a choice of phrase (`--phrase`);
    the file of another set is `<set>_<run>.json`. A set whose scorer is
    `eval_youtube`, YouTube-SL-25, is scored by `eval_youtube.py` and its row
    added, on validation only. The figures are drawn for the sets whose clips
    `plot_segmentation.py` reads (`figure_sets`).

    Validation predictions go to `experiments/predictions/`, test predictions to
    `benchmark/predictions/` — separate directories so that
    `score.py benchmark/predictions/*.json` can never silently mix a dev score
    into the benchmark table.

    No script is given a decoder here: the prediction, the YouTube scores and
    the figures each read the decoder of the run from the checkpoint, where
    training kept it.
    """
    import subprocess

    from experiments.checkpoints import checkpoints

    # Lightning appends -v1, -v2 rather than overwriting, so a second run with
    # the same name and date leaves the *earlier* run's best.ckpt in place.
    # Take the newest and say which, or a rerun silently evaluates the old model.
    candidates = checkpoints(run_dir, "best")
    if not candidates:
        print(f"no best*.ckpt in {run_dir} — skipping test")
        return
    checkpoint = candidates[-1]
    if len(candidates) > 1:
        print(f"note: {len(candidates)} checkpoints here, testing the newest "
              f"({checkpoint.name}); others: {[c.name for c in candidates[:-1]]}")

    from benchmark.prediction_file import run_file_name, run_id

    from experiments.dataset_adapter import figure_sets, registry

    registered = registry()
    here = Path(__file__).resolve().parent
    # predict_2026.py makes the folder of its --out
    folder = (here.parent / "benchmark" / "predictions" if split == "test"
              else here / "predictions")
    names = val_datasets.split(",")

    def predictions(name: str) -> Path:
        return folder / run_file_name(name, run_dir.name)

    steps = []
    for name in names:
        if registered[name].scorer() == "benchmark":
            steps += [[sys.executable, str(here.parent / "benchmark" / "predict_2026.py"),
                       "--dataset", name, "--split", split, "--model", str(checkpoint),
                       *(["--phrase", phrase] if name == "dgs_corpus" else []),
                       "--label", run_id(run_dir.name), "--out", str(predictions(name))],
                      [sys.executable, str(here.parent / "benchmark" / "score.py"),
                       str(predictions(name))]]
    if split == "validation" and any(registered[name].scorer() == "eval_youtube"
                                     for name in names):
        # YouTube dev on both sets: raw is what selected the checkpoint, filtered
        # is reported beside it for information
        youtube_scores = run_dir / "youtube_dev.json"
        steps.append([sys.executable, str(here / "eval_youtube.py"),
                      "--run", run_dir.name, "--set", "both",
                      "--device", plot_device, "--json", str(youtube_scores)])
        # after every score and before the figures: it only runs when all the
        # numbers were written, since a row with a missing one is worse than no
        # row, and a figure that fails to draw must not cost the run its row.
        # Never for a dry or --limit run, which are all named _scratch_*.
        # Without dgs_corpus in the list this run writes no DGS file, and
        # add_result_row.py takes only a file of this run's checkpoint, so a file
        # of an earlier run of the same id is not read: the DGS columns are blank.
        if not run_dir.name.startswith("_scratch_"):
            steps.append([sys.executable, str(here / "add_result_row.py"),
                          "--run", run_dir.name, "--note", note,
                          "--youtube", str(youtube_scores),
                          "--dgs", str(predictions("dgs_corpus"))])
    # both views, ten clips each, beside the checkpoint. A table row says a
    # model over-segments; the figures say where and against what.
    steps.append([sys.executable, str(here / "plot_segmentation.py"),
                  "--run", run_dir.name, "--datasets", ",".join(figure_sets(names)),
                  "--clips", "20",
                  "--zoom-clips", "10", "--level", "phrase", "--device", plot_device,
                  "--phrase", phrase] + plot_references(here.parent, figure_sets(names)))

    output = []
    for step in steps:
        print(f"\n$ {' '.join(step)}")
        result = subprocess.run(step, capture_output=True, text=True)
        print(result.stdout or result.stderr)
        output.append(result.stdout or result.stderr)
        if result.returncode != 0:
            print(f"test step failed ({result.returncode})")
            break

    (run_dir / f"{split}_results.log").write_text("\n".join(output))
    print(f"wrote {run_dir}/{split}_results.log")


def dry_run(args) -> None:
    """Build data and model, run one forward pass, report shapes. No training.

    Checks the parts a wrapper can actually break — the item list, windowing,
    collation, and that the pose dimensions the dataset produces match what the
    model expects — without burning a GPU allocation to find out.
    """
    import torch

    import sign_language_segmentation.train as upstream_train

    from sign_language_segmentation.datasets.common import Split
    # the subclass we actually train with, so a dry run exercises our loss —
    # levels, class weights and the Dice guard — not just upstream's forward
    from experiments.validation_metrics import ValidationMetricsModel

    # the *patched* factory, so the dry run sees what training sees:
    # frame-uniform sampling, one loader per validation set, and our worker
    # counts. Importing common.get_dataloader directly tested none of it.
    loaders = {}
    for split, batch_size in ((Split.TRAIN, args.batch_size), (Split.DEV, 1)):
        loader = upstream_train.get_dataloader(split=split,
                                               dataset_names=args.datasets,
                                               args=args, batch_size=batch_size,
                                               persistent_workers=False)
        # the dev split comes back as one loader per validation set
        loaders[split] = loader[0] if isinstance(loader, list) else loader
        print(f"{split}: {len(loaders[split].dataset)} clips, "
              f"{len(loaders[split])} batches of {batch_size}")

    datum = loaders[Split.TRAIN].dataset[0]
    joints, dims = datum["pose"].shape[1:3]
    print(f"\nfirst clip     pose {tuple(datum['pose'].shape)}  "
          f"(joints={joints}, dims={dims})")
    for level in ("sign", "sentence"):
        bio = datum["bio"][level]
        counts = {int(v): int((bio == v).sum()) for v in bio.unique()}
        print(f"  {level:<9} BIO counts {counts}  (UNK=0, O=1, B=2, I=3)")

    batch = next(iter(loaders[Split.TRAIN]))
    print(f"\nbatch          pose {tuple(batch['pose'].shape)}  "
          f"lengths {batch['lengths'].tolist()}")

    options = {
        "pose_dims": (joints, dims), "hidden_dim": args.hidden_dim,
        "encoder_depth": args.encoder_depth, "learning_rate": args.learning_rate,
        "steps_per_epoch": len(loaders[Split.TRAIN]), "max_epochs": args.epochs,
        "dice_loss_weight": args.dice_loss_weight, "optimizer": args.optimizer,
        "attn_nhead": args.attn_nhead, "attn_ff_mult": args.attn_ff_mult,
        "attn_dropout": args.attn_dropout, "fps_aug": args.fps_aug,
        "frame_dropout": args.frame_dropout, "num_frames": args.num_frames}
    # with upstream's loader, as upstream's train() does for --finetune_from, so that a
    # dry run loads the source too; but on the CPU, and without lr_scale_backbone
    model = (upstream_train.load_model(model_dir=args.finetune_from, device="cpu",
                                       config_overrides=options, eval_mode=False)
             if args.finetune_from else ValidationMetricsModel(**options))
    print(f"parameters     {sum(p.numel() for p in model.parameters()):,}")

    model.eval()
    with torch.no_grad():
        out = model(batch["pose"], timestamps=batch.get("timestamps"),
                    lengths=batch.get("lengths"))
    print(f"forward        sign {tuple(out['sign'].shape)}  "
          f"sentence {tuple(out['sentence'].shape)}")

    loss = model.step(batch, name="dry_run")
    print(f"levels         {ValidationMetricsModel.levels}"
          f"  class weights {'set' if ValidationMetricsModel.class_weights else 'none'}")
    print(f"decoder        {model.decoder.name}"
          f"  (kept in the checkpoint as decode={model.hparams['decode']})")
    print(f"loss           {float(loss):.4f}")
    print("\ndry run OK — data, model and loss all wire up")


if __name__ == "__main__":
    main()
