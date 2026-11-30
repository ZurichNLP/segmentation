# Experiments

Training and finetuning. [`../benchmark/`](../benchmark/) stays inference-only on published checkpoints; anything with a training loop lives here.

`python experiments/readme_page.py` writes `experiments/README.html`: this file as one page, with its tables laid out for reading. The page is not committed; [`readme_page.py`](readme_page.py) says how it is made.

## Basic model

```mermaid
flowchart LR
    A["Pose sequence<br/>B × T × 50 × 3<br/>T ≤ 1024"]
    B["Temporal U-Net 1<br/>T → T/2 → T<br/>B × T × 384<br/>RF ≈ 69 frames"]
    C["Temporal U-Net 2<br/>T → T/2 → T/4 → T/8 → T<br/>B × T × 384<br/>combined RF ≈ 331 frames"]
    D["4× RoPE Transformer<br/>B × T × 384<br/>context: full T-frame window"]
    E["Sign BIO head<br/>B × T × 4"]
    F["Phrase BIO head<br/>B × T × 4"]

    A --> B --> C --> D
    D --> E
    D --> F
```

The two temporal U-Nets learn progressively wider local motion patterns while restoring the original frame rate after each block. Together they give each frame an approximately 331-frame receptive field (about 6.6 seconds at 50 fps). The Transformer then relates every frame to the complete training window. Both heads retain the original temporal resolution and predict one BIO distribution per input frame. Full validation and test videos are processed as independent 1024-frame Transformer chunks, the last one padded, with padding masked throughout the model ([`masked_model.py`](masked_model.py)).

## Rules

The [benchmarking rules](../benchmark/README.md#rules) apply unchanged: one evaluation protocol for every run, inherited from 2023. An experiment may change the *model*; it may not change how it is scored. Final numbers come from `benchmark/score.py` on the same DGS test clips, so an experiment row and a benchmark row are directly comparable.

Each run reports **dev** numbers here — test is for the final benchmark table only.

## Where a run writes

Nothing a run writes is in the repository. Each folder is a key of the paths file (see Locations in [`../README.md`](../README.md)), and `python -m paths` shows them.

| What | Key | Notes |
|---|---|---|
| Run folders: checkpoints, `run_config.json`, the data report, figures | `outputs.dist` | A run folder is `dist/<run>` relative to `segment-any-sign/`, in `train.py` and in upstream's training code. `train.py` therefore makes `dist` a link to this folder when it starts, and must be run from inside `segment-any-sign/`. If `dist` exists and leads somewhere else, it stops and says what to move. `add_result_row.py`, `eval_youtube.py` and `plot_segmentation.py` read `<outputs.dist>/<run>` |
| Run files of Weights & Biases | `outputs.wandb` | W&B makes its own `wandb` folder inside the folder it is given, so the files are in `<outputs.wandb>/wandb/`. `--wandb_dir` on the command line is kept. With `--no_wandb` the key is not needed |
| Caches: YouTube-SL-25 pose headers, cues and alignment measures, and class weights | `outputs.cache` | Rebuilt from the data when missing |
| SLURM logs | `outputs.slurm` | SLURM cannot read the paths file: it takes the folder from the `#SBATCH --output` line of [`pretrain_youtube.slurm`](pretrain_youtube.slurm), written with SLURM's `%u` as `/scratch/<user>/segment-any-sign/slurm`. That is `outputs.slurm` as long as `output_dir` is `/scratch/<user>/segment-any-sign`; keep the two the same. `train.py` links the log into the run folder as `slurm.out`, and prints a warning into the log when it is not in `outputs.slurm` |

`run_config.json` records, under `paths`, the paths file the run read and the folder of every key in it. So `train.py` reads the whole file when it starts, before any work: a value that is not a location stops the run there, with an error that names the key, also in a key the run does not use. A dry run does the same. `--help` needs no location.

`run_config.json` also records the command of the run as it was typed, under `command_as_typed`, and every option of `train.py` as it was given or as its default, under `options`. Its `command` is the line without the options of `train.py`, and a file without `options` has only that line. `options` and `command_as_typed` also go into the config of the W&B run, the copy that stays when scratch deletes the run folder after 30 days. When the job starts python by its full path, as [`pretrain_youtube.slurm`](pretrain_youtube.slurm) does, `command_as_typed` begins with the full path of the python interpreter, and that path goes to W&B too.

A run folder keeps two checkpoints: `best.ckpt`, the validation with the best selection metric, and `last.ckpt`, the last validation, written again at every validation ([`checkpoints.py`](checkpoints.py)). In a run folder written before `checkpoints.py` existed, `last.ckpt` is a copy of `best.ckpt`: compare `global_step`. Both are written to `<name>.part` and renamed, so a kill during a write leaves the file before it whole; no reader matches a `.part` file. Every script that is given a run folder reads `best.ckpt`; `eval_youtube.py` and `plot_segmentation.py` read `last.ckpt` when given `--which last`.

Every checkpoint of a run keeps that record, as it is in `run_config.json`, under the key `run_config`, beside the weights and the hyperparameters; [`run_record.py`](run_record.py) prints it, or one key of it. A raw checkpoint therefore holds the folders and the host of its run, so a model is given to other people through upstream's export to `model.safetensors` and `config.json`, which drops them.

To submit the pretraining job, from inside `segment-any-sign/` with the `sas` environment active:

```bash
python -m paths outputs.slurm               # once: SLURM opens the log before the script runs
sbatch experiments/pretrain_youtube.slurm   # its header documents the arguments
```

The job runs in the checkout it was submitted from, with the `python` that was on `PATH` at submission. Before training it checks that python, and every location it needs with `python -m paths`, and stops with a message when one cannot be used.

## Starting from a checkpoint

`--finetune_from`, upstream's option, starts a run from the weights of a `.ckpt`, a run folder (its `best.ckpt`) or upstream's safetensors export, whose float tensors are bf16. From inside `segment-any-sign/` with the `sas` environment active, with the `--max_time` of the recorded DGS runs (upstream's default stops a run after 30 minutes):

```bash
python experiments/train.py --run_name <NN>_dgs_from_youtube --decode b-honouring \
    --max_time 00:11:00:00 --finetune_from dist/<run>/best.ckpt
```

From a `.ckpt`, the run is one from scratch apart from its weights: its options apply, every tensor of the source is loaded, and optimiser, schedule and step start anew. Upstream's export keeps in bf16 the RoPE buffers `inv_freq` too, which are computed, not trained: a run from an export differs from one from scratch in those as well, so a comparison starts from a `.ckpt`. `--lr_scale_backbone` scales the learning rate of the backbone, not of the heads; at its default of 1 both train at one rate, as from scratch.

Only the weights come from the source, not the decoder kept in it: the decoder is `--decode`, else `b-honouring`. `finetune_source` in the record keeps the file, its sha256, its step and its run's record, when kept.

A source of another shape stops the run with torch's error when the model is built, so start with `--dry-run`. A size mismatch in `frame_cnn.0.encoder_layers.0.0.weight` is `--velocity`, any other comes from `--hidden_dim`, `--attn_nhead` or `--attn_ff_mult`, and missing or unexpected keys come from `--encoder_depth`.

## What differs 2023 vs 2026, apart from the architecture

Read off both codebases (`v2023 src/` and `main sign_language_segmentation/`). This is the candidate list to ablate.

### Data and features

| | 2023 | 2026 |
|---|---|---|
| source | TFDS `holistic-25` build | raw `.pose` + `.eaf`, read directly |
| fps | fixed 25 | native 50 |
| pose cleanup | own `pose_utils.pose_hide_legs` — zeroes 8 leg points **and their confidences** | `preprocess_pose`: `pose_hide_legs` → `reduce_holistic` → `normalize_mean_std` (pose-anonymization) |
| face | dropped | dropped |
| extra features | E4 only: optical flow + 3D hand normalisation | velocity (fps-normalised), always on |
| model input | **75 joints x 3** (x, y, z). Body 33 + 21 + 21 hands: `pose_hide_legs` *zeroes* the 8 leg points but keeps them. E4 appends optical flow as a 4th channel | **50 joints x 6** (x, y, z + velocity). `reduce_holistic` *removes* the legs, leaving 8 body points — shoulders, elbows, wrists, hips — plus 21 + 21 hands, so 42 of 50 joints are hands |

### Labels

| | 2023 | 2026 |
|---|---|---|
| BIO ids | `O=0, B=1, I=2` | `UNK=0, O=1, B=2, I=3` |
| span → frames | `build_bio`: B on the first frame at or after the span start, then I **stopping one frame short** of the end. Compares in seconds | `create_bio_from_times` (what `fps_aug` selects): same start rule, but I **includes** the last frame at or before the end. Compares in milliseconds. Without `fps_aug` it is `create_bio`, which floors the start instead |
| phrase = | first gloss → last gloss | the `Deutsche_Übersetzung` tier's own bounds |
| clip set | keeps signer-videos with no glosses | drops them |
| split | TFDS split config | `splits.json`, extending `split.3.0.0-uzh-document` |

### Training

| | 2023 | 2026 |
|---|---|---|
| sampling | whole videos, no windowing | random 1024-frame windows |
| augmentation | **none** | `fps_aug` (25–50 random per clip, 5% tempo stretch), `frame_dropout` 0.15, `body_part_dropout` 0.1 |
| loss | NLL with **inverse class-frequency weights** per level | plain NLL + **Dice on the sign head** (weight 1.5) |
| loss masking | `(loss * mask).mean()` — scaled by mask density | `(loss * mask).sum() / mask.sum()` |
| optimiser | Adam, lr 1e-3, `ReduceLROnPlateau` | AdamW (wd 0.01), lr 5e-4, OneCycle |
| epochs / patience | 100 / 20 | 400–500 / 100 |

### Inference and scoring

| | 2023 | 2026 |
|---|---|---|
| decoding | thresholds `b`/`o`, tuned per level on dev | argmax (`likeliest`) |
| long clips | whole sequence in one pass | chunked at `num_frames` (1024) |
| selection metric | dev loss, early stopping | harmonic mean of sign and phrase IoU |
| reported | frame F1, IoU, % | IoU only |

## Ablations on the Public DGS Corpus

Filled in as runs land. **Validation numbers**, scored by `benchmark/score.py` through the same protocol the benchmark uses. Ablations stay on dev.

The runs below trained with every trick off, the defaults of the time. Since 2026-09-15 `train.py` defaults to `--fps-aug on`, `--tempo-stretch on`, frame dropout 0.15, body-part dropout 0.1 and attention dropout 0.1 (see [Runs](#runs)), so a new DGS run gets them too unless it passes the flags to turn them off.

The 2026 shipped checkpoint is the reference, not a row we produced.

| | | Sign | | | | | Phrase | | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Run** | **Change** | **F1-ma** | **F1-mi** | **IoU** | **%** | **mF1S** | **F1-ma** | **F1-mi** | **IoU** | **%** | **mF1S** |
| *— baselines from 2023: original v2023 pipeline, TFDS build at 25 fps, threshold decoding; frame F1 left out of the bold —* | | | | | | | | | | | |
| 2023 E1s (60/50, 90/90) | thresholds tuned in the 2023 paper | 0.560 | 0.710 | **0.628** | **1.049** | **0.518** | 0.572 | 0.871 | 0.810 | **1.035** | **0.375** |
| 2023 E4s (60/50, 80/80) | " | 0.558 | 0.713 | 0.618 | 1.059 | 0.497 | 0.574 | 0.874 | 0.809 | 1.260 | 0.354 |
| 2023 E1s (50/50, 50/50) | thresholds of the 2023 paper without tuning | 0.560 | 0.710 | 0.625 | 1.121 | **0.518** | 0.572 | 0.871 | **0.816** | 1.794 | 0.310 |
| 2023 E4s (50/50, 50/50) | " | 0.558 | 0.713 | 0.619 | 1.136 | 0.499 | 0.574 | 0.874 | 0.803 | 1.644 | 0.313 |
| *— baselines —* | | | | | | | | | | | |
| 2026 shipped | reference | **0.525** | **0.812** | **0.610** | **0.970** | **0.496** | 0.476 | 0.888 | 0.793 | 0.549 | 0.051 |
| `00_2026_baseline` | all tricks on, batch 32, lr 1e-3 | 0.510 | 0.800 | 0.598 | 1.067 | 0.465 | **0.515** | **0.905** | **0.822** | **0.744** | **0.204** |
| *— recipe of `00_2026_baseline`, no class weights, B-ignoring decoder —* | | | | | | | | | | | |
| `06_dgs_like_00` | recipe of `00_2026_baseline`, mean of 3 seeds: 42, 43, 44 | 0.552 | 0.832 | 0.620 | 1.080 | 0.552 | 0.543 | 0.905 | 0.821 | 1.331 | 0.337 |
| *— learning-rate sweep —* | | | | | | | | | | | |
| `01_basic_lr1e-2` | all tricks off, batch 64 | 0.450 | 0.746 | 0.430 | 1.356 | 0.230 | 0.513 | 0.892 | 0.787 | 2.082 | 0.106 |
| `01_basic_lr3e-3` | " | 0.476 | 0.768 | 0.485 | 1.100 | 0.335 | 0.526 | 0.904 | 0.821 | 0.878 | 0.176 |
| `01_basic_lr1e-3` | " | **0.519** | **0.813** | **0.587** | 1.121 | **0.464** | 0.544 | **0.911** | **0.831** | 1.080 | 0.286 |
| `01_basic_lr5e-4` | " | 0.515 | 0.805 | 0.566 | 1.035 | 0.430 | **0.545** | 0.905 | 0.823 | 1.280 | **0.333** |
| `01_basic_lr3e-4` | " | 0.511 | 0.803 | 0.573 | 1.026 | 0.453 | 0.540 | 0.907 | 0.828 | 1.036 | 0.308 |
| `01_basic_lr1e-4` | " | 0.502 | 0.796 | 0.538 | **1.022** | 0.416 | 0.542 | 0.904 | 0.812 | 1.108 | 0.310 |
| `01_basic_lr3e-5` | " | 0.487 | 0.774 | 0.524 | 1.058 | 0.352 | 0.531 | 0.907 | 0.819 | 0.805 | 0.185 |
| `01_basic_lr1e-5` | " | 0.464 | 0.748 | 0.471 | 1.264 | 0.234 | 0.525 | 0.902 | 0.812 | **0.981** | 0.148 |
| `01_basic_lr3e-6` | " | 0.063 | 0.076 | 0.346 | 9.619 | 0.065 | 0.197 | 0.436 | 0.036 | 8.351 | 0.000 |
| `01_basic_lr1e-6` | " | 0.038 | 0.047 | 0.351 | 3.000 | 0.053 | 0.199 | 0.436 | 0.043 | 10.217 | 0.000 |
| *— YouTube pretraining, no training on DGS, B-honouring decoder; the sign head was never trained, so its sign columns carry no bold —* | | | | | | | | | | | |
| `02_pretrain_youtube_repro` | YouTube row 11, the start of every finetuning run | 0.251 | 0.369 | 0.225 | 1.740 | 0.038 | **0.311** | 0.563 | 0.573 | **0.969** | 0.237 |
| `02_pretrain_youtube_padding_refactor` | YouTube row 10, the best YouTube row on DGS phrase mF1S | 0.237 | 0.305 | 0.267 | 0.558 | 0.073 | 0.298 | **0.573** | **0.588** | 0.942 | **0.246** |
| *— class weights, B-honouring decoder —* | | | | | | | | | | | |
| `03_dgs_scratch_s42` | defaults since 2026-09-15, inverse class weights | 0.522 | 0.695 | 0.591 | 1.240 | 0.451 | 0.517 | 0.823 | 0.814 | 4.067 | 0.109 |
| `05_dgs_w1-5-1_s42` | as above, weights 1,5,1 | **0.594** | **0.813** | 0.523 | **0.859** | **0.559** | **0.581** | **0.908** | 0.488 | **0.511** | 0.350 |
| `05_dgs_w1-20-1_s42` | as above, weights 1,20,1 | 0.529 | 0.714 | **0.611** | 1.228 | 0.492 | 0.567 | 0.890 | **0.818** | 1.502 | **0.352** |
| `05_dgs_w2-80-1_s42` | as above, weights 2,80,1 | 0.436 | 0.612 | 0.573 | 1.328 | 0.387 | 0.545 | 0.835 | 0.798 | 3.698 | 0.123 |
| *— recipes of earlier rows, no class weights, B-honouring decoder —* | | | | | | | | | | | |
| `04_dgs_like_00_s42` | recipe of `00_2026_baseline` | **0.562** | **0.821** | **0.134** | **0.206** | **0.231** | 0.526 | **0.907** | 0.005 | 0.004 | 0.005 |
| `04_dgs_noweights_nodrop_video_s42` | recipe of `01_basic_lr1e-3` | 0.523 | 0.807 | 0.035 | 0.055 | 0.081 | **0.538** | 0.902 | **0.037** | **0.035** | **0.032** |
| *— from scratch and from YouTube row 11, weights 1,5,1, B-honouring decoder —* | | | | | | | | | | | |
| `06_dgs_control` | from scratch, as `05_dgs_w1-5-1_s42`, mean of 3 seeds: 42, 43, 44 | **0.602** | **0.818** | 0.554 | 0.907 | **0.580** | 0.587 | 0.907 | 0.533 | 0.539 | 0.338 |
| `06_dgs_from_youtube` | as above, `--finetune_from` YouTube row 11, mean of 3 seeds: 42, 43, 44 | 0.582 | 0.794 | **0.562** | **0.992** | 0.554 | **0.590** | **0.909** | **0.639** | **0.654** | **0.378** |
| *— learning rate when finetuning from YouTube row 11, seed 42, B-honouring decoder —* | | | | | | | | | | | |
| `06_dgs_from_youtube_s42` | reference: lr 1e-3, backbone lr x1 | **0.577** | **0.791** | **0.554** | **1.003** | **0.548** | **0.591** | 0.910 | **0.718** | **0.717** | **0.397** |
| `07_dgs_from_youtube_bb03_s42` | backbone lr x0.3 (`--lr_scale_backbone 0.3`) | 0.570 | 0.783 | 0.517 | 0.944 | 0.507 | 0.576 | **0.911** | 0.560 | 0.465 | 0.309 |
| `07_dgs_from_youtube_bb01_s42` | backbone lr x0.1 | 0.544 | 0.761 | 0.454 | 0.941 | 0.436 | 0.567 | 0.908 | 0.521 | 0.416 | 0.269 |
| `07_dgs_from_youtube_bb001_s42` | backbone lr x0.01 | 0.517 | 0.741 | 0.381 | 0.748 | 0.357 | 0.541 | 0.906 | 0.394 | 0.250 | 0.158 |
| `07_dgs_from_youtube_lr3e-4_s42` | lr 3e-4 for every part, backbone lr x1 | 0.567 | 0.778 | 0.525 | 0.961 | 0.496 | 0.580 | **0.911** | 0.554 | 0.464 | 0.305 |

Bold marks the best within each group; `%` is best nearest **1**. Predictions live in `experiments/predictions/` (dev), kept apart from `benchmark/predictions/` (test) so the two can never be scored together.

A row whose change ends in *mean of 3 seeds* is the mean over the runs of those seeds, named `<run>_s<seed>`. `score.py --mean` prints it under their three rows, from their unrounded values, rounded once:

```bash
python benchmark/score.py experiments/predictions/06_dgs_like_00_s4{2,3,4}.json --mean
python benchmark/score.py experiments/predictions/06_dgs_control_s4{2,3,4}.json --mean
python benchmark/score.py experiments/predictions/06_dgs_from_youtube_s4{2,3,4}.json --mean
```

**Padding is masked at evaluation** ([`masked_model.py`](masked_model.py)): a long clip's last 1024-frame chunk is padded and the padding masked, where it used to end at the final frame instead. The 2026 shipped row is re-scored that way. The `00` and `01` rows are not: their numbers predate `--decode` and used the B-ignoring decoder, so re-scoring them now would change the decoder too. Measured on all 12 models under today's decoder, masking moves their F1, IoU and mF1S by at most 0.002 and `%` by at most 0.004.

### Baselines from 2023

E1s and E4s of Moryossef & Jiang (2023), not runs of ours. They are run on validation with the original v2023 pipeline, as [`../benchmark/`](../benchmark/README.md) runs them on test, and scored by `score.py` like every row. A row names its thresholds as `(sign b/o, phrase b/o)`: those tuned in the 2023 paper, or its 50/50 without tuning.

**`06_dgs_control` is ahead of both tuned 2023 models in sign mF1S, and both are ahead of it in phrase IoU and `%`.** The v2023 pipeline reads the TFDS build at 25 fps, so the frame F1 of these rows is computed at 25 fps, against 50 fps in every other row. It is not comparable with them and is left out of the bold. At 25 fps their IoU, `%` and mF1S also depend on the rule that turns the gold times into frames, so small differences from the rows at 50 fps are not findings.

The predictions ran in `sas2023`, with pyarrow 25.0.1, on commit `3f7707e`, from `segment-any-sign/`; see the setup in [`../README.md`](../README.md#setup):

```bash
python benchmark/predict_dgs_2023.py --split validation --model model_E1s-1.pth --sign-b 60 --sign-o 50 --phrase-b 90 --phrase-o 90 --out experiments/predictions/2023_E1s_tuned.json
python benchmark/predict_dgs_2023.py --split validation --model model_E4s-1.pth --sign-b 60 --sign-o 50 --phrase-b 80 --phrase-o 80 --out experiments/predictions/2023_E4s_tuned.json
python benchmark/predict_dgs_2023.py --split validation --model model_E1s-1.pth --sign-b 50 --sign-o 50 --phrase-b 50 --phrase-o 50 --out experiments/predictions/2023_E1s_5050.json
python benchmark/predict_dgs_2023.py --split validation --model model_E4s-1.pth --sign-b 50 --sign-o 50 --phrase-b 50 --phrase-o 50 --out experiments/predictions/2023_E4s_5050.json
```

### Baselines

The 2026 shipped checkpoint against the same architecture trained by us — all tricks on, batch 32, lr 1e-3, 500 epochs, no hyperparameter search, selected on `validation_mean_mf1s` rather than IoU.

**The two split perfectly by level**: shipped takes every Sign column, ours takes every Phrase column. Phrase `%` goes 0.549 → 0.744 and phrase mF1S 0.051 → 0.204, while sign IoU slips 0.610 → 0.598. Which half of that is the selection metric and which is our training is not yet separated — that needs a run selected on `hm_iou` under otherwise identical settings.

### Learning-rate sweep

Ten runs differing only in learning rate, spanning four decades. Every trick is off — dice loss, all three dropouts and velocity — leaving upstream's `fps_aug` on (whose 5% tempo-stretch branch, found later, labels frames from the wrong instant; `--fps-aug on` now selects our own, [`fps_augment.py`](fps_augment.py)), at batch 64 with `adamw-onecycle`, 500 epochs and patience 50. None hit the 5-hour cap; runtimes ran 21 min (lr 1e-2, best epoch 20) to 4h14m (lr 1e-5, best epoch 482).

**The optimum is inside the range and broad.** By the selection metric, mean of sign and phrase mF1S: 5e-4 gives 0.382, 3e-4 gives 0.381, 1e-3 gives 0.375. Those three are a plateau, not a ranking — with no seed replicates a 0.007 spread is not a result. Both tails fall away monotonically, so no wider sweep is needed.

Within the plateau the metrics disagree, in a way worth keeping: **1e-3** leads IoU (hm 0.688) while **3e-4** emits close to the right number of segments at both levels (sign `%` 1.026, phrase `%` 1.036), which is what mF1S rewards and IoU cannot see. **5e-4** tops mean mF1S but over-segments phrases (`%` 1.280), so its lead rests on a metric its own `%` column undercuts.

At 3e-6 and below the model never improved past its first validation — best epoch 1, phrase mF1S 0.000, and eight to ten times too many phrase segments. Those two rows bracket the sweep rather than measure a learning rate.

### Class weights

Four runs differing only in `--class-weights`, seed 42, with the defaults since 2026-09-15 and frame-uniform sampling. They are scored with the B-honouring decoder, so they do not compare with the rows above.

**More weight on B gives more segments**, in these single-seed runs. Sign `%` goes from 0.86 with weight 5 to 1.33 with weight 80, and phrase `%` from 0.51 to 3.70. The inverse weights put B at 49 for signs and 269 for phrases, and give phrase `%` 4.07. Weight 5 has the best sign mF1S and the lowest IoU: it predicts too few segments.

### Repeats of earlier rows

`00_2026_baseline` and `01_basic_lr1e-3` trained without class weights and were scored with the B-ignoring decoder. The repeats train with their recipes (`--class-weights none`, `--sampling video`), with our fps augmentation with tempo stretch and no early stopping, and are scored like every run of ours, with the B-honouring decoder. **Without class weights that decoder finds few segments**: sign IoU is 0.134 and 0.035, and phrase mF1S is 0.005 and 0.032. So these rows do not compare with `00` and `01`. One seed each.

### Finetuning from the YouTube checkpoint

`06_dgs_control` trains as `05_dgs_w1-5-1_s42` did, with three seeds. `06_dgs_from_youtube` trains the same way, from the weights of row 11 of [Pretraining on YouTube](#runs) (`--finetune_from`, see [Starting from a checkpoint](#starting-from-a-checkpoint)). Each `07_*` run is `06_dgs_from_youtube_s42` with the one option its change names. `06_dgs_like_00` trains as `04_dgs_like_00_s42` did, with three seeds. It uses the B-ignoring decoder, for the selection of its checkpoint and for scoring, as a model trained without class weights is decoded.

**Starting from the YouTube checkpoint does not improve sign mF1S**: over three seeds, `06_dgs_from_youtube` is below `06_dgs_control` in sign F1 and mF1S, while its number of sign segments is closer to the gold (`%`). Its phrase columns are higher at `best.ckpt`, which is chosen on these same 12 clips, so that difference is not yet a result.

**A lower learning rate for the backbone is worse, and worse the lower it is**: every `07_*` run is below `06_dgs_from_youtube_s42` in sign and phrase mF1S. One seed each.

**`06_dgs_like_00` is ahead of `00_2026_baseline` in mF1S at both levels**, with the same decoder; what explains the gap (the code of the time, the fps augmentation, early stopping, the masking of padding) is not separated.

The rows `02_pretrain_youtube_repro` and `02_pretrain_youtube_padding_refactor` are rows 11 and 10 of [Pretraining on YouTube](#runs), not trained on DGS. YouTube trains the phrase head only, so their sign columns measure a sign head that was never trained.

The `06_*` and `07_*` runs trained on commit `3f7707e`, each on one GPU, submitted with `sbatch --wrap` from `segment-any-sign/`. The command of each, as typed, is in `run_config.json` of its run folder, in the config of its W&B run, and in its submit line in SLURM's accounting (`sacct`). `--finetune_from` named a copy of `best.ckpt` of row 11; `finetune_source` in the record keeps its sha256 and its step.

## Pretraining on YouTube

Stage one of the staged design borrowed from [Segment Any Text](../literature/segment-any-text/) — weak, plentiful labels first, precise and scarce ones after. Subtitle timings stand in for their newline-derived boundaries: no alignment step, no filtering for subtitle quality, straight to BIO. The [ACL SRW paper](../literature/2025-temporal-boundary-identification/) shows that recipe trains.

**Phrase level only.** A subtitle cue is a translation unit, not a sign, so this stage can supervise the phrase head and nothing else. The sign head has no signal here.

### The data

The folder `data.youtube_sl25.root` of the paths file ([`../paths.uzh.yaml`](../paths.uzh.yaml) names the copy at UZH) — 2.8 TB. The loader keeps pose headers, cues and alignment measures in the folder `outputs.cache`; they are keyed by video id and do not record which corpus folder they came from, so delete them when `data.youtube_sl25.root` changes.

| | |
|---|---|
| pose files | 38,857 `.pose`, MediaPipe Holistic |
| subtitle files | 38,878 `.vtt` |
| estimated duration | **~3,700 hours** (median 3.8 min, mean 5.7 min, max 49 min per video) |
| estimated cues | **~2.4M** (median 33 per video, median cue 4.3 s) |
| subtitle languages | en 16,110, ase 3,357, hu 1,685, pl 1,583, ja 1,063, de 1,002, fr 921, it 882, es 812, ru 706, … |

For scale: DGS train is 91 hours and 61k phrases, so this is **~40x the hours** and **~40x the phrase-level units**.

### Runs

All phrase level, all dev. **In domain** is the YouTube-SL-25 dev set, given twice: *filtered* is the 82 videos over 46 sign languages whose subtitle timings survive `DEV_FILTER`, reported for information; *raw* is all 167, and is the set runs select on — every run except run 4, which selected on filtered. Both sets are scored automatically after training, and a finished run appends its own row via [`add_result_row.py`](add_result_row.py), with `--note` as the `change` column. **Out of domain** is DGS validation, which these models never train on.

| | | | | Filtered YouTube dev | | | | Raw YouTube dev | | | | Out of domain (DGS) | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **#** | **run** | **change** | **step** | **F1-ma** | **IoU** | **%** | **mF1S** | **F1-ma** | **IoU** | **%** | **mF1S** | **F1-ma** | **IoU** | **%** | **mF1S** |
| — | Seq2Seq + attention (ACL SRW 2025)\* | reference | — | 0.60 | 0.62 | 0.95 | — | — | — | — | — | — | — | — | — |
| 1 | `02_pretrain_youtube-2026.09.09` | DGS-measured inverse weights (O 1.8, B 269, I 2.3), 100k steps | 16,426 | 0.490 | **0.868** | 2.001 | 0.294 | 0.464 | **0.866** | 1.998 | 0.268 | 0.224 | 0.578 | 4.863 | 0.206 |
| 2 | `02_pretrain_youtube-2026.09.10` | weights 2,20,1, 50k steps | 23,237 | **0.552** | 0.463 | 0.309 | 0.161 | **0.531** | 0.434 | 0.289 | 0.136 | 0.255 | 0.280 | 0.020 | 0.000 |
| 3 | `02_pretrain_youtube_b80-2026.09.10` | weights 2,80,1, 50k steps | 17,628 | 0.530 | 0.852 | 1.301 | 0.370 | 0.510 | 0.845 | 1.204 | **0.341** | 0.299 | 0.588 | 0.684 | 0.206 |
| 4 | `02_pretrain_youtube_filtered-2026.09.12` | as 3, plus `--sample-schedule linear` (noisy videos 1.00 → 0.25), 40k steps, selected on filtered dev | 8,013 | 0.527 | 0.852 | 1.230 | 0.375 | 0.506 | 0.840 | 1.176 | 0.333 | 0.320 | **0.591** | 0.535 | 0.130 |
| 5 | `02_pretrain_youtube_fpsaug-2026.09.13` | as 3, plus `--fps-aug on` (20-60 fps around 30), 40k steps | 17,228 | 0.541 | 0.863 | **1.091** | 0.374 | 0.521 | 0.857 | **1.029** | **0.341** | 0.270 | 0.586 | 0.736 | 0.215 |
| 6 | `02_pretrain_youtube_fpsaug_fdrop-2026.09.13` | as 5, plus `--frame_dropout 0.15` (full window), 40k steps | 12,420 | 0.534 | 0.861 | 1.285 | 0.373 | 0.515 | 0.860 | 1.226 | 0.340 | 0.308 | 0.579 | **0.959** | 0.131 |
| 7 | `02_pretrain_youtube_fpsaug_tempo-2026.09.13` | as 5, plus `--tempo-stretch on` (5%, clock at 24/30/60 fps), 40k steps | 9,615 | 0.538 | 0.859 | 1.140 | **0.380** | 0.519 | 0.845 | 1.113 | 0.340 | 0.296 | 0.581 | 0.571 | 0.103 |
| 8 | `02_pretrain_youtube_frame_combo-2026.09.14` | as 5, plus `--tempo-stretch on` and `--frame_dropout 0.15` (full window), 40k steps | 17,629 | 0.542 | 0.865 | 1.226 | 0.364 | 0.522 | 0.851 | 1.129 | 0.328 | **0.321** | 0.578 | 0.873 | 0.207 |
| 9 | `02_pretrain_youtube_frame_combo_hand_attn-2026.09.14` | as 8, plus `--body_part_dropout 0.1` and `--attn_dropout 0.1`, 40k steps | 15,225 | 0.532 | 0.854 | 1.245 | 0.371 | 0.516 | 0.851 | 1.171 | **0.341** | 0.281 | 0.544 | 0.810 | 0.175 |
| 10 | `02_pretrain_youtube_padding_refactor-2026.09.15` | as 9, plus padding masked end to end ([`masked_model.py`](masked_model.py)), 40k steps | 14,824 | 0.533 | 0.843 | 1.141 | 0.373 | 0.516 | 0.829 | 1.090 | 0.338 | 0.298 | 0.588 | 0.942 | **0.246** |
| 11 | `02_pretrain_youtube_repro-2026.11.23` | as 10, run again by gsantm on commit 11a152a | 20,433 | 0.538 | 0.864 | 1.213 | 0.374 | 0.519 | 0.856 | 1.170 | 0.336 | 0.311 | 0.573 | 0.969 | 0.237 |

`step` is the optimiser step of the selected checkpoint, chosen on `validation_mean_mf1s`, not the step the run stopped at — every run so far selected between 8k and 23k, so the back half of each bought nothing. `%` is best nearest **1**.

Row 11 repeats row 10, most likely with the same seed (`--seed` defaults to 42), so the gap between them is run-to-run spread. Bold marks cover rows 1–10.

The sign head of the checkpoint of row 11 was never trained, so every run that starts from it ([Starting from a checkpoint](#starting-from-a-checkpoint)) starts with the same sign head.

**Defaults since 2026-09-15 are row 9's recipe**: `--fps-aug on`, `--tempo-stretch on`, frame dropout 0.15, body-part dropout 0.1 and attention dropout 0.1, in both `train.py` and `pretrain_youtube.slurm`. Rows 1–9 each spell out what they turned on, so they read the same as before; any run launched after this without those flags gets the recipe.

**Filtering the dev set moves every number up**: frame F1 by about 0.02 and mF1S by 0.025–0.042 across all runs, which is what scoring against labels that are less wrong should do. It keeps the ranking of runs 1–3; runs 3 and 4 swap on mF1S (filtered 0.370 vs 0.375, raw 0.341 vs 0.333), a gap inside the selection asymmetry described below.

Both YouTube columns come from [`eval_youtube.py`](eval_youtube.py) on the written checkpoint, and DGS from `benchmark/score.py` on written predictions; all three call the same [`../metrics/`](../metrics/) code and the same decoder. Before masking, the scorer reproduced run 3's training-time numbers to three decimals, which is the check that matters since the two paths share no code above `metrics/`.

**Every row is scored with padding masked** ([`masked_model.py`](masked_model.py)); upstream's model attended to the zeros padding each video's last chunk. Rows 1–9 were re-scored after the fact, so their `step` was still *selected* on the unmasked validation; row 10 trained, selected and scored with masking throughout. Measured on the same checkpoints, masking moves YouTube frame F1 by at most 0.006, IoU by 0.005 and mF1S by 0.003, and DGS by at most 0.002 (`%` 0.009). The one clear effect is YouTube `%`, down by up to 0.062 and nearer 1 for every over-segmenting run: a padded tail no longer adds spurious segments. Rankings are unchanged apart from ties inside that noise.

**The two YouTube columns are the same sets for every row.** Raw is the 167 hash-selected held-out videos; filtered is the 82 of those passing `DEV_FILTER`, a strict subset; neither overlaps the 38,578 training videos, identical across all four runs. Run 4 was scored after the quality cache grew to the whole training corpus, so run 3 was re-scored alongside it and reproduced its row exactly — the sets, scorer and decoder had not moved. One asymmetry remains that re-scoring cannot remove: runs 1–3 *selected* their checkpoint on raw dev and run 4 on filtered, so each is slightly favoured in the column it selected on. Differences of ±0.01 between rows 3 and 4 are inside that.

**The sampling schedule (4 vs 3) is a wash in domain**: mF1S +0.005 filtered and −0.008 raw, frame F1 −0.003, `%` nearer 1 (1.23 against 1.30). Out of domain it gains frame F1 but drops DGS mF1S from 0.206 to 0.130, with `%` falling to 0.54 — it under-segments DGS. The 40k against 50k OneCycle length is a second difference between the two runs.

Each run writes two figures per validation set beside its checkpoints, and logs them to W&B: `segments_<set>_phrase_120s.png` is two minutes of ribbons, `segments_<set>_phrase_1024f.png` one 1024-frame window with a keyframe strip and the subtitle text. See [`plot_segmentation.py`](plot_segmentation.py).

\* Their best YouTube-ASL row, Table 3 ([notes](../literature/2025-temporal-boundary-identification/)), scored on **their** YouTube-ASL split, not ours: ASL alone against our 56 languages, ResNet-101 over RGB and optical flow against MediaPipe pose, and their own decoding. Not a like-for-like score, but the only published point on subtitle-supervised YouTube segmentation.
