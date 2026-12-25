"""Log the benchmark's full metric set at validation, not just IoU.

Upstream validates on IoU alone (`validation_sign_iou`, `validation_phrase_iou`,
`validation_hm_iou`). IoU cannot see over-merging — one prediction spanning two
gold segments scores as well as two correct ones — which is exactly the failure
mode the 2026 model shows at phrase level (see ../benchmark/README.md). Watching
only IoU during training means not noticing it until the test run.

So this subclass adds every metric from [`../metrics/`](../metrics/), computed as
`benchmark/score.py` computes them but in frames: a batch holds no times, so IoU,
`%` and mF1S are scored against the gold in frames of its labels, where `score.py`
scores them in time (`README.md` of this folder says by how much the two differ).
The values of the clips are averaged as `score.py` averages a table, with `aggregate`
of `../metrics/`: frame F1, IoU and `%` are the `np.mean` of the per-clip values, and
mF1S comes from the counts summed over the clips. The IoU, `%` and mF1S of the
other decoders are averaged by `aggregate` too. It logs them beside upstream's —
**on train as well as validation**, under matching names (`train_sign_iou` /
`validation_sign_iou`, and so on) so W&B can overlay the two curves in one panel.

Upstream's `validation_hm_iou` is not logged: upstream logs it in its own
`validation_step`, which this class overrides and never calls, and
`validation_hm_iou_ours` replaces it. **Selection is on
`validation_mean_mf1s`** — the mean of sign and phrase mF1S, over the levels the
run trains and the validation set annotates (the `levels` of its adapter,
[`dataset_adapter.py`](dataset_adapter.py)), so a phrase-only run (YouTube) reports
phrase mF1S, and a set without phrase gold reports sign mF1S. mF1S counts matched
segments, so unlike IoU it penalises the merging the 2026 model shows; selecting
on it picks checkpoints that segment rather than merely cover. Two consequences
worth stating: our checkpoints are no longer selected the way the published 2026
model was, and the mean is dominated by the sign level, since phrase mF1S runs
far lower. `--select-on hm_iou` restores upstream's choice; `--select-on
sign_mf1s` or `phrase_mf1s` selects on one level's mF1S, which validation logs for
each level of the mean, 0.0 when no clip was scored at it.

**IoU, `%` and mF1S are computed on the segments of the decoder of the run**
([`../metrics/decoders.py`](../metrics/decoders.py)), which `train.py` sets from
`--decode`; frame F1 does not depend on it. So the decoder decides the selection
metric too. Its name is kept in every checkpoint, as the hyperparameter `decode`.
Every checkpoint also keeps the record of its run, the content of its
run_config.json, under the key `run_config` (`on_save_checkpoint`).

**Train and validation are not measured on the same thing**, and the overlay
should be read with that in mind: training batches are random 1024-frame windows
with augmentation applied, while validation runs whole videos with none. Expect
train to look easier. The gap between the curves is still the useful signal — it
is where overfitting shows up.

Cost of the forward passes: none at validation. Upstream runs two forward passes
per validation batch and ours would be a third, so instead the forward is computed
once and cached for all three — which makes validation one forward pass *cheaper*
than it was before these metrics existed. Training pays one extra forward every
`metrics_every_n_steps` steps (9, about once per epoch at batch 64). Scoring pays
frame F1 once, and IoU, `%` and mF1S once for each decoder (see the paragraph on
the other decoders below). Measured in November 2026 on an Apple M3 Max laptop,
on the labels of the 12 DGS validation clips in
`experiments/predictions/05_dgs_w1-5-1_s42.json` (18 clip-levels with gold):
0.10 s for frame F1, and 0.11 to 0.12 s for each decoder. Each is the best of
three runs, timed with `time.perf_counter`, of a loop over the 18 that calls
what `_accumulate` calls on the stored BIO labels: `frame_f1` and
`frame_f1_micro` for frame F1, and for a decoder its `decode`, then
`global_iou`, `segment_percentage` and `segment_counts`.

**The other decoders are scored at validation too**: IoU, `%` and mF1S of each
decoder that is not the decoder of the run, logged for each validation set under
`decoders/`, with the name of the decoder at the end. They are for reading, and
nothing selects on them. Each costs its own IoU, `%` and mF1S, the 0.11 to 0.12 s
for each decoder measured above. Train batches score the decoder of the run only.

**Padding is masked** ([`masked_model.py`](masked_model.py)): every forward here
passes the batch's `lengths`, and the model's BatchNorm is the masked one, so a
window shorter than the batch — or a long video's padded last chunk — is computed
exactly as it would be alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sign_language_segmentation.metrics import bio_labels_to_segments  # noqa: E402
from sign_language_segmentation.model.model import PoseTaggingModel  # noqa: E402
from sign_language_segmentation.utils.bio import BIO  # noqa: E402

# upstream UNK=0, O=1, B=2, I=3  ->  ours O=0, B=1, I=2, and the names of the levels
from metrics import (BIO_2026_TO_OURS, DECODERS, LEVELS,  # noqa: E402
                     aggregate, choose_decoder, frame_scores, segment_scores)

from experiments.masked_model import (masked_encode, masked_forward,  # noqa: E402
                                      use_masked_batchnorm)

def _remap(labels: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(labels)
    for src, dst in BIO_2026_TO_OURS.items():
        out[labels == src] = dst
    return out


#: our BIO ids, in the order the confusion matrix indexes them
CLASSES = ("O", "B", "I")


#: the per-clip values of a level, each a list with one entry per clip, as `aggregate`
#: of `metrics` reads them
PER_CLIP = ("frame_f1", "frame_f1_micro", "iou", "percentage", "mf1s_counts")

#: the per-clip values of a level under each other decoder: those of `segment_scores`,
#: since no decoder moves the frame F1
OTHER_PER_CLIP = ("iou", "percentage", "mf1s_counts")


def _empty() -> dict:
    # "others" holds, by decoder name, the values of each clip (OTHER_PER_CLIP) under
    # the decoders that are not the decoder of the run. It stays empty outside
    # validation.
    return {our: {**{key: [] for key in PER_CLIP}, "confusion": None, "others": {}}
            for our in LEVELS.values()}


def _clips(lists: dict, keys) -> list[dict]:
    """The values of each clip, from `lists`, which holds for each key one list with an
    entry for each clip: the records `aggregate` averages."""
    return [dict(zip(keys, clip)) for clip in zip(*(lists[key] for key in keys))]


class ValidationMetricsModel(PoseTaggingModel):
    """PoseTaggingModel reporting the benchmark's metrics on train and validation.

    Every checkpoint keeps the decoder of its run, and the velocity of its input when
    `train.py` built it, among its hyperparameters (`__init__`).

    Also restores 2023's **inverse class-frequency weighting** when it is set.
    Upstream replaced that weighting with a Dice term on the sign head, so
    switching Dice off leaves a plain unweighted NLL that is neither model's
    loss. `class_weights` is set by `train.py` before training starts.
    """

    #: {"sign": [...], "sentence": [...]}, one weight per BIO class, or None for
    #: upstream's unweighted NLL. Set before the model is constructed.
    class_weights = None

    #: names of the validation dataloaders, in the order they are passed to
    #: `trainer.fit`. The **first is in-domain** and supplies the selection
    #: metric; the rest are logged for information only.
    val_dataset_names = ("dev",)

    #: the levels each validation set annotates, by upstream's names, in the
    #: order of `val_dataset_names`; `train.py` sets both. The mean mF1S of a set
    #: runs over the levels the run trains and the set annotates.
    val_dataset_levels = (("sign", "sentence"),)

    #: which heads carry supervision. Subtitle pretraining sets ("sentence",):
    #: masking the sign loss would still compute it, and scoring a head with no
    #: gold wastes a decode per clip.
    levels = ("sign", "sentence")

    #: The decoder of the run (`metrics/decoders.py`): it turns the predicted
    #: labels into the segments that IoU, `%` and mF1S are computed on, so it
    #: decides the selection metric and with it the checkpoint that is kept.
    #: `train.py` sets it from `--decode` before the model is constructed; left
    #: alone it is the default, `b-honouring`. Its name is kept in the
    #: checkpoint: see `__init__`.
    decoder = choose_decoder(None)

    #: Whether the input of the run has velocity, from `--velocity`: `train.py` sets it
    #: before the model is built. Kept in every checkpoint of the run as the
    #: hyperparameter `velocity` (see `__init__`), where `load_checkpoint` of
    #: benchmark/predict_2026.py reads it. None, the default, keeps no key: a model built
    #: outside `train.py` keeps none, and is read off its `pose_dims`.
    velocity = None

    #: The record of the run, as in its run_config.json: `train.py` sets it from
    #: `write_run_config` before the model is built. Every checkpoint keeps it
    #: under a key of its own, "run_config" (`on_save_checkpoint`). None in a dry
    #: run and wherever no record was written; no checkpoint gets the key then.
    run_config = None

    #: gradient accumulation, so the LR schedule can be sized in *optimiser*
    #: steps. Upstream is handed batches per epoch and OneCycleLR steps once per
    #: optimiser step, so with accumulation the schedule would be N times too
    #: long and never finish its decay.
    accumulate = 1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # same parameters and buffers, so checkpoints stay interchangeable with
        # plain PoseTaggingModel; only training statistics on padded batches differ
        use_masked_batchnorm(self.frame_cnn)
        # The decoder belongs to the model: the checkpoint was selected with it.
        # Upstream's `__init__` has saved its own arguments as hyperparameters,
        # which Lightning writes into every checkpoint under `hyper_parameters`;
        # this adds one key to them, `decode`. Plain `PoseTaggingModel` still
        # loads such a checkpoint, because its `**kwargs` takes the key, but it
        # does not keep it: `load_checkpoint` of benchmark/predict_2026.py
        # reads it from the file.
        self.save_hyperparameters({"decode": self.decoder.name})
        # The velocity of the input of the run, beside the decoder, when `train.py` set
        # it. A run whose option and data disagree (`pose_dims`, from the shape of its
        # items) stops here, before its first step: `takes_velocity` checks the two.
        if self.velocity is not None:
            from benchmark.predict_2026 import takes_velocity

            self.save_hyperparameters({"velocity": self.velocity})
            takes_velocity(self)
        # The record keeps the decoder too, as `args.decode`; `train.py` sets both
        # from one decoder (`set_decoder`). A model is not built while the two
        # differ, so no checkpoint can name two decoders, and a run stops here,
        # before its first step. Readers take the decoder from `decode` only.
        if self.run_config is not None:
            recorded = self.run_config.get("args", {}).get("decode")
            if recorded != self.decoder.name:
                raise ValueError(f"the record of the run names the decoder {recorded!r}, "
                                 f"the model decodes with {self.decoder.name!r}: "
                                 f"they come from one --decode and must agree")
        if self.accumulate > 1:
            import math
            self.steps_per_epoch = max(1, math.ceil(self.steps_per_epoch
                                                    / self.accumulate))
        if self.class_weights:
            import torch.nn as nn
            for level, attr in (("sign", "sign_loss_fn"),
                                ("sentence", "phrase_loss_fn")):
                # only supervised levels are measured, so a one-head run has no
                # entry for the other and must leave its loss function alone
                if level not in self.class_weights:
                    continue
                weight = torch.tensor(self.class_weights[level], dtype=torch.float)
                # NLLLoss is a Module, so Lightning moves the weight with the model
                loss_fn = nn.NLLLoss(reduction="none", weight=weight)
                # ...but `_WeightedLoss` registers that weight as a *persistent*
                # buffer, so it lands in every checkpoint under a key plain
                # `PoseTaggingModel` has never heard of, and a strict load fails:
                # "Unexpected key(s) in state_dict: phrase_loss_fn.weight". The
                # weight is a property of the loss, not of the trained model, and
                # `__init__` rebuilds it from `class_weights` on any resume — so
                # re-register it non-persistently and keep it out of the file.
                del loss_fn.weight
                loss_fn.register_buffer("weight", weight, persistent=False)
                setattr(self, attr, loss_fn)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Keep the record of the run in the checkpoint, so that a copy says how it was trained.

        Lightning calls this for every checkpoint it writes, so `best.ckpt` and
        `last.ckpt` both keep it. A key of its own beside `state_dict`, not a
        hyperparameter: upstream's class ignores it when it loads, and upstream's
        export to safetensors, which copies `hyper_parameters` into config.json,
        and its `slim_checkpoint` leave it out, as W&B, which is given the
        hyperparameters, does. A raw checkpoint therefore holds the folders and
        the host of its run: a model is given to other people through the
        export, which drops them.
        """
        # read back by `run_record.record_of`
        if self.run_config is not None:
            checkpoint["run_config"] = self.run_config

    #: compute train metrics every N steps. 9 ~= once per epoch at batch 64 over
    #: 586 clips; 1 would roughly double training cost.
    metrics_every_n_steps = 9

    #: set for the duration of one validation_step so upstream's two internal
    #: forward passes reuse ours instead of recomputing it
    _cached_log_probs = None

    encode = masked_encode

    def forward(self, pose_data, timestamps=None, lengths=None):
        if self._cached_log_probs is not None:
            return self._cached_log_probs
        return masked_forward(self, pose_data, timestamps, lengths)

    def _accumulate(self, batch, collected: dict, log_probs=None,
                    others: bool = False) -> None:
        """Score one batch into `collected`, as benchmark/score.py would, in frames.

        With `others`, the segment metrics of the decoders that are not the
        decoder of the run are collected too, under `others` of each level. Only
        validation asks for it: IoU, `%` and mF1S are paid once more for each
        decoder (timed in the module docstring).
        """
        with torch.no_grad():
            if log_probs is None:
                log_probs = self.forward(batch["pose"],
                                         timestamps=batch.get("timestamps"),
                                         lengths=batch.get("lengths"))

            for upstream_name, our in LEVELS.items():
                if upstream_name not in self.levels:
                    continue
                gold_all = batch["bio"][upstream_name]
                for i in range(len(batch["pose"])):
                    gold = gold_all[i]
                    num_frames = int((gold != BIO["UNK"]).sum())
                    if num_frames == 0:
                        continue

                    gold_segments = bio_labels_to_segments(gold[:num_frames])
                    # annotated clips only, as the benchmark scores by default:
                    # an unannotated clip is a free 1.0 on every metric
                    if not gold_segments:
                        continue

                    # .float() because `precision="bf16-mixed"` can hand back
                    # bf16, which numpy cannot convert (upstream's own
                    # likeliest_probs_to_segments trips on this too)
                    probs = log_probs[upstream_name][i][:num_frames].cpu().float()
                    gold_bio = _remap(gold[:num_frames].cpu()).numpy()
                    pred_bio = _remap(probs.argmax(dim=1)).numpy()
                    # The decoder of the run, on the labels in our ids (UNK
                    # became O, which every decoder treats alike). Which one
                    # matters: `b-ignoring` never looks at B, so two segments
                    # that touch are one; `b-honouring` needs a B to open a
                    # segment, so a model that predicts few B gets few segments.
                    pred_segments = self.decoder.decode(pred_bio)

                    bucket = collected[our]
                    # gold x pred counts over O/B/I, summed across clips. Macro and
                    # micro F1 both hide *which* class is wrong, and every failure
                    # so far has been one class: O predicted everywhere, then B.
                    pair = np.bincount(gold_bio.astype(int) * 3 + pred_bio.astype(int),
                                       minlength=9).reshape(3, 3)
                    bucket["confusion"] = pair if bucket["confusion"] is None \
                        else bucket["confusion"] + pair
                    # labels=None matches score.py: average over present classes
                    for key, value in frame_scores(pred_bio, gold_bio, labels=None).items():
                        bucket[key].append(value)
                    for key, value in segment_scores(pred_segments, gold_segments,
                                                     num_frames).items():
                        bucket[key].append(value)

                    if not others:
                        continue
                    # the same labels under each other decoder: what the segment
                    # metrics of this model would be with it. Frame F1 is not
                    # repeated, since no decoder moves it.
                    for name, decoder in DECODERS.items():
                        if name == self.decoder.name:
                            continue
                        other = bucket["others"].setdefault(
                            name, {key: [] for key in OTHER_PER_CLIP})
                        for key, value in segment_scores(decoder.decode(pred_bio),
                                                         gold_segments, num_frames).items():
                            other[key].append(value)

    def step(self, batch, name: str):
        """Upstream's step, restricted to the heads that carry supervision.

        Upstream iterates both heads unconditionally, so an unsupervised one
        cannot be skipped by hiding its labels — this mirrors its loss instead.
        Kept deliberately close to the original; the changes are the `levels`
        filter, the matching guard on the sign-head Dice term, and passing the
        batch's `lengths` to the forward. That last one is why this never
        delegates to `super().step()`, even with both heads supervised: upstream
        calls the forward without lengths, which would leave padding unmasked.
        """
        pose_data = batch["pose"]
        batch_size = len(pose_data)
        log_probs = self.forward(pose_data, timestamps=batch.get("timestamps"),
                                 lengths=batch.get("lengths"))

        total_loss = torch.zeros(1, device=self.device).squeeze()
        for pred_type, loss_fn in (("sign", self.sign_loss_fn),
                                   ("sentence", self.phrase_loss_fn)):
            if pred_type not in self.levels:
                continue
            gold = batch["bio"][pred_type]
            loss = loss_fn(log_probs[pred_type].transpose(1, 2), gold)
            mask = (gold != BIO["UNK"]).float()
            masked_loss = (loss * mask).sum() / mask.sum().clamp(min=1)
            total_loss = total_loss + masked_loss
            self.log(f"{name}_{pred_type}_loss", masked_loss,
                     batch_size=batch_size, prog_bar=True)

        self.log(f"{name}_loss", total_loss, batch_size=batch_size)

        # The Dice term is defined on the sign head only. It is inlined rather
        # than delegated to `super().step()`, which would recompute the forward
        # *and* add the NLL of every head including the unsupervised one — with
        # --levels sign that silently trained the phrase head as well.
        if self.hparams.dice_loss_weight > 0.0 and "sign" in self.levels:
            sign_gold = batch["bio"]["sign"]
            mask = (sign_gold != BIO["UNK"]).float()
            sign_probs = log_probs["sign"].exp()
            pred_sign = (sign_probs[:, :, BIO["B"]] + sign_probs[:, :, BIO["I"]]) * mask
            gold_sign = (sign_gold >= BIO["B"]).float() * mask
            dice_num = 2.0 * (pred_sign * gold_sign).sum()
            dice_den = pred_sign.sum() + gold_sign.sum() + 1e-6
            dice_loss = (1.0 - dice_num / dice_den) * self.hparams.dice_loss_weight
            total_loss = total_loss + dice_loss
            self.log(f"{name}_dice_loss", dice_loss, batch_size=batch_size)
        return total_loss

    def _log_collected(self, collected: dict, prefix: str, annotated=None) -> None:
        """Log means, the two IoUs' harmonic mean, and the mF1S selection metric.

        The values of the clips are averaged by `aggregate`, as `score.py` averages
        a table. `annotated` is the levels the validation set annotates; None for
        training batches, whose levels are the run's.
        """
        ious, mf1s = {}, {}
        for our, bucket in collected.items():
            if not bucket["frame_f1"]:
                continue
            # np.mean of the per-clip values; mF1S aggregated micro over the corpus,
            # from the summed counts, never averaged per clip
            averaged = aggregate(_clips(bucket, PER_CLIP))
            for key in ("frame_f1", "frame_f1_micro", "iou", "percentage"):
                self.log(f"{prefix}_{our}_{key}", averaged[key], prog_bar=False)
            ious[our] = averaged["iou"]
            mf1s[our] = averaged["mf1s"]
            self.log(f"{prefix}_{our}_mf1s", mf1s[our], prog_bar=False)

        self._log_classes(collected, prefix)

        # mirrors upstream's validation_hm_iou, which is not logged here: upstream
        # logs it in its own `validation_step`, which this class never calls. Ours
        # is named differently to avoid ever shadowing the metric that selects the
        # checkpoint in upstream's training.
        sign, phrase = ious.get("sign", 0.0), ious.get("phrase", 0.0)
        if sign > 0 and phrase > 0:
            self.log(f"{prefix}_hm_iou_ours", 2 * sign * phrase / (sign + phrase))

        # The checkpoint selection metric. Always logged at validation — a metric
        # the trainer monitors must exist from the first validation epoch or
        # EarlyStopping raises. At train time it is logged only when a batch was
        # actually sampled: with few steps per epoch, `metrics_every_n_steps` can
        # skip whole epochs, and logging 0.0 for those would draw a sawtooth.
        # Averaged over the levels the run trains *and* the set annotates. During
        # subtitle pretraining the sign head is masked, so counting an absent sign
        # mF1S as 0.0 would halve every logged value — monotonic, so selection
        # still worked, but the number itself was meaningless. The same holds for
        # a validation set without gold at a level the run trains.
        annotated = self.levels if annotated is None else annotated
        supervised = [our for our, upstream in (("sign", "sign"), ("phrase", "sentence"))
                      if upstream in self.levels and upstream in annotated]
        # At validation the mF1S of each level of the mean is logged at every
        # validation, 0.0 when no clip was scored at it, the value the mean
        # counts: `--select-on sign_mf1s` monitors it, and a monitored metric
        # must exist from the first validation, or EarlyStopping stops the run.
        if prefix.startswith("validation"):
            for our in supervised:
                if our not in mf1s:
                    self.log(f"{prefix}_{our}_mf1s", 0.0, prog_bar=False)
        # At train time, log only when a batch was actually scored. Testing the
        # sign bucket specifically would never fire in a phrase-only run, which
        # silently dropped `train_mean_mf1s` from exactly the runs that have one
        # head.
        if prefix == "validation" or any(collected[our]["frame_f1"]
                                         for our in supervised):
            self.log(f"{prefix}_mean_mf1s",
                     sum(mf1s.get(our, 0.0) for our in supervised) / len(supervised),
                     prog_bar=(prefix == "validation"))

    def _log_other_decoders(self, collected: dict, prefix: str) -> None:
        """IoU, `%` and mF1S of the decoders that are not the decoder of the run.

        Under a `decoders/` prefix of their own, with the name of the decoder at
        the end: `decoders/validation_dgs_corpus_sign_iou_b-ignoring`. They are
        for reading only. Nothing selects on them, and the metrics of the decoder
        of the run keep their names.
        """
        for our, bucket in collected.items():
            for name, other in bucket["others"].items():
                if not other["iou"]:
                    continue
                stem = f"decoders/{prefix}_{our}"
                # averaged as for the decoder of the run, by `aggregate`; mF1S micro
                # over the corpus
                averaged = aggregate(_clips(other, OTHER_PER_CLIP),
                                     keys=("iou", "percentage"))
                for key in ("iou", "percentage", "mf1s"):
                    self.log(f"{stem}_{key}_{name}", averaged[key])

    def _log_classes(self, collected: dict, prefix: str) -> None:
        """Per-class shares and scores, under a `classes/` prefix of their own.

        The gold share is logged beside the predicted one so the panel carries its
        own reference line: a model calling 27% of frames B against a gold 0.48%
        is visible immediately, rather than after someone goes and measures it.
        """
        for our, bucket in collected.items():
            pair = bucket.get("confusion")
            if pair is None or not pair.sum():
                continue
            total = float(pair.sum())
            for index, name in enumerate(CLASSES):
                hit = float(pair[index, index])
                gold = float(pair[index].sum())
                pred = float(pair[:, index].sum())
                precision = hit / pred if pred else 0.0
                recall = hit / gold if gold else 0.0
                f1 = (2 * precision * recall / (precision + recall)
                      if precision + recall else 0.0)
                stem = f"classes/{prefix}_{our}_{name}"
                self.log(f"{stem}_pred_share", pred / total)
                self.log(f"{stem}_gold_share", gold / total)
                self.log(f"{stem}_precision", precision)
                self.log(f"{stem}_recall", recall)
                self.log(f"{stem}_f1", f1)

    #: log gradient diagnostics every N optimiser steps. Cheap — one pass over
    #: 5.7M gradients against a ~0.6 s step — but not free, so it is a knob.
    grad_log_every = 1

    def on_before_optimizer_step(self, optimizer) -> None:
        """Gradient diagnostics, once per optimiser step, *before* clipping.

        Lightning calls this hook immediately before `_clip_gradients`, so these
        are the raw norms — which is what you need to choose a clip threshold.
        With accumulation the gradient here is already the accumulated one, so
        the norms describe the effective batch, not the micro-batch.

        Per-module norms separate a genuinely large update from one head blowing
        up: the phrase head sits on a class that is 0.6% of frames, and its
        gradient is the heavy-tailed one.
        """
        if self.grad_log_every <= 0 or self.global_step % self.grad_log_every:
            return
        total = torch.zeros((), device=self.device)
        biggest = torch.zeros((), device=self.device)
        for name, module in (("cnn", self.frame_cnn),
                             ("input_norm", self.input_norm),
                             ("encoder", self.encoder_attn),
                             ("sign_head", self.sign_bio_head),
                             ("phrase_head", self.sentence_bio_head)):
            squares = [p.grad.pow(2).sum() for p in module.parameters()
                       if p.grad is not None]
            if not squares:
                continue
            group = torch.stack(squares).sum()
            total = total + group
            self.log(f"grad/norm_{name}", group.sqrt())
            peaks = [p.grad.abs().max() for p in module.parameters()
                     if p.grad is not None]
            biggest = torch.maximum(biggest, torch.stack(peaks).max())
        self.log("grad/norm", total.sqrt(), prog_bar=False)
        self.log("grad/max_abs", biggest)

    _train_collected = None

    def on_train_epoch_start(self) -> None:
        if self._train_collected is None:
            self._train_collected = _empty()

    def training_step(self, batch, *args):
        loss = super().training_step(batch, *args)
        if self._train_collected is None:
            self._train_collected = _empty()
        if self.global_step % self.metrics_every_n_steps == 0:
            self._accumulate(batch, self._train_collected)
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_collected = {name: _empty() for name in self.val_dataset_names}

    def validation_step(self, batch, batch_idx=0, dataloader_idx=0):
        """One forward per batch, metrics tagged by which validation set it came from.

        Upstream's own `validation_step` is deliberately not called: it logs
        `validation_sign_iou` and friends under fixed names, which collide across
        dataloaders and would be silently averaged over datasets of different
        domains. Our metrics are a superset of those, and are tagged per set.
        """
        name = self.val_dataset_names[dataloader_idx] \
            if dataloader_idx < len(self.val_dataset_names) else str(dataloader_idx)

        with torch.no_grad():
            log_probs = masked_forward(self, batch["pose"],
                                       timestamps=batch.get("timestamps"),
                                       lengths=batch.get("lengths"))
        # let `step` reuse the forward rather than recompute it for the loss
        self._cached_log_probs = log_probs
        try:
            loss = self.step(batch, name=f"validation_{name}")
        finally:
            self._cached_log_probs = None

        self._accumulate(batch, self._val_collected[name], log_probs=log_probs,
                         others=True)
        return loss

    def on_validation_epoch_end(self) -> None:
        # train metrics are flushed here so both sides share one cadence: an
        # epoch is 603 steps on YouTube and 10 on DGS, so epoch-end would put
        # the two curves on incomparable x-axes
        if self._train_collected is not None:
            self._log_collected(self._train_collected, "train")
            self._train_collected = _empty()

        for index, name in enumerate(self.val_dataset_names):
            annotated = self.val_dataset_levels[index]
            self._log_collected(self._val_collected[name], f"validation_{name}", annotated)
            # once for each set, under its own name: nothing monitors these
            self._log_other_decoders(self._val_collected[name], f"validation_{name}")
            if index == 0:
                # the in-domain set also supplies the unqualified names the
                # trainer monitors for checkpointing and early stopping
                self._log_collected(self._val_collected[name], "validation", annotated)
