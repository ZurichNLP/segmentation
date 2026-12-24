# Benchmark

Inference-only evaluation: run existing models over the curated datasets, score with [`../metrics/`](../metrics/), produce the table. No training here — that is a future `experiments/`.

## Rules

**One evaluation protocol for every model, inherited from Moryossef & Jiang (2023). Deviate only for an explicit bug, and record why.**

Same rule [`../metrics/`](../metrics/) follows for metric definitions. It fixes the clip list, split, filters and gold: the annotated times. IoU, `%` and mF1S are computed in time, so every model runs at its own frame rate and is scored against the same gold ([`../metrics/`](../metrics/README.md#in-time)). Frame F1 is computed on each model's own frames and labels, and is not comparable between frame rates. A newer model is measured against those whether or not it was built for them.

SignSuisse (DSGS) is scored by the same protocol, as a zero-shot set: no model is trained on it, its 100 validation clips, 50 of each annotator, serve the reports of [`../experiments/`](../experiments/README.md#zero-shot-on-signsuisse-dsgs) and its 400 test clips the final benchmark only, and it has no phrase gold, so its phrase columns stay blank.

A model's dedicated **preprocessing is not part of the protocol**: that is the model, not the measurement.

Nor is its **decoder**, the step from the label of each frame to segments ([`../metrics/`](../metrics/README.md#decoders)): it belongs to the row. Rows are reported by one rule: a model trained **without class weights** with the `b-ignoring` decoder, a model trained **with class weights** with the `b-honouring` decoder. A model trained without class weights predicts few B, and `b-honouring` opens a segment only on a B. No script applies the rule: the person who launches a run or scores a checkpoint chooses with `--decode`. Frame F1 does not depend on the decoder; IoU, `%` and mF1S do.

| deviation taken | why it is a bug, not a preference |
|---|---|
| 3 of 17 test clips dropped | no annotation at all — a free ~1.0 on every metric |
| upstream `segment_f1` dropped | computed `(p*r)/(p+r)`, half an F1; `mF1S` replaces it |
| IoU, `%` and mF1S scored in time: the gold is the annotated span in milliseconds, both ends included; predicted frame n is the instant n / fps | the gold was the annotation turned into each model's own frames, by a rule of its own: `floor` at 25 fps for the 2023 models, a search at 50 fps for ours, both with floating-point errors at the bounds. Models at different frame rates were scored against different golds; on validation the rule alone moved the sign mF1S of a 2023 model by 0.05 |
| two gold spans with the same start and end count once | 23 validation signs are annotated twice, once on the tier of each hand; the 2023 gold counted them twice |

## Running it

```bash
conda activate sas2023                                    # the 2023 model only
python benchmark/predict_2023.py --split test --model model_E4s-1.pth

conda activate sas                                        # the 2026 model + scoring
python benchmark/predict_2026.py --split test
python benchmark/score.py benchmark/predictions/*.json
```

`--dataset signsuisse` makes `predict_2026.py` and `predict_2023.py` predict the SignSuisse (DSGS) clips of [`../datasets/signsuisse/load.py`](../datasets/signsuisse/load.py) instead of the Public DGS Corpus, `dgs_corpus`, the default: `--dataset` takes the names of `BENCHMARK` in [`../datasets/__init__.py`](../datasets/__init__.py). The options of the DGS clips of `predict_2026.py`, `--source`, `--fps` and `--phrase`, are refused with another dataset.

`predict_2026.py` decodes with the decoder named by `--decode`, else with the one kept in the checkpoint (a checkpoint of ours keeps the decoder of its training run), else with `b-honouring`. The shipped model, which is what runs without `--model`, keeps no decoder, since its `config.json` is upstream's: the script takes `b-ignoring` for it, the decoder it ships with. The prediction file names its decoder under `decode`. It gives the model its input with velocity or without it as the configuration of the model keeps it, under `velocity`, where a checkpoint of ours keeps `--velocity` of its run. A model that keeps none, as the shipped one and every checkpoint written before the key was kept, takes velocity when its `pose_dims` give 6 values per joint, and not with 3. A kept value that `pose_dims` contradicts stops the script with an error that names both.

`score.py` scores the segments stored in a prediction file. With `--decode <name>` it scores the stored frame labels instead, decoded again with that [decoder](../metrics/README.md#decoders), so one file serves every decoder: `python benchmark/score.py experiments/predictions/05_dgs_w1-5-1_s42.json --decode i-runs-kept`. The file is not changed, and the row names the decoder. It is for a file of `predict_2026.py`, whose segments were decoded from its stored labels. A file whose `thresholds` are not empty is refused: `predict_2023.py` decodes its segments from the probabilities with thresholds and stores only the argmax as labels, so `--decode` must not be pointed at `benchmark/predictions/*.json`.

`--mean` adds one row under the files' rows: the mean of their unrounded values, rounded once. It is the row of an experiment run with several seeds ([`../experiments/`](../experiments/README.md#ablations-on-the-public-dgs-corpus)), labelled with the run's name, for example `06_dgs_control (mean of 3)`. It stops with an error unless the files, two or more, are seeds of one run: each model name ends in a different `_s<seed>`, and the name without it, the dataset, split, thresholds and decoder are the same. Each file is scored as it is without the option.

`--where KEY=VALUE` scores only the clips whose `group` holds KEY with the value VALUE: a SignSuisse clip keeps its annotator there, so `--where annotator=JV` gives the rows of the clips of one annotator. It works with `--mean`, and a file in which no clip meets the condition is refused.

`redecode.py` changes the decoder that a prediction file is stored with. Its docstring, which `python benchmark/redecode.py --help` prints, says what it does, when to use it and when not.

The format of a prediction file is defined once, in [`prediction_file.py`](prediction_file.py): the record of a clip, the run-length encoding of its frame labels, the order of the fields of a file, the names of the files, and how a file written before its decoder was kept is read. Both prediction scripts write through it; `score.py`, `redecode.py`, `../experiments/train.py` and `../experiments/add_result_row.py` read through it. It imports numpy only, so that `predict_2023.py` imports it in `sas2023`.

The 2023 scripts take the files of the tag `v2023` of the repository they read, the weights of a model and the decoder of `run_2023_segmentation.py`, from the tag on first use, into `.cache/v2023/` at its root (`v2023_file` of [`../datasets/public_dgs_corpus/load.py`](../datasets/public_dgs_corpus/load.py)), so `predict_2023.py` also runs on a fresh clone, once the tag is fetched. Each file is written to a temporary file in that folder and renamed, so a killed write leaves no cut file under its name.

For the Public DGS Corpus, clips, filters and gold come from [`../datasets/public_dgs_corpus/load.py`](../datasets/public_dgs_corpus/load.py) for every model: `iter_clips` reads the TFDS build at 25fps, `iter_clips_native` the archived `.pose` originals at 50fps. Each model gets the one it was developed against. Predictions land in `predictions/*.json` as segments plus RLE'd frame labels, with the gold spans as annotated, in whole milliseconds (`gold_ms`).

The two folders are keys of the paths file, `data.public_dgs_corpus.tfds` and `data.public_dgs_corpus.downloads`: see Locations in [`../README.md`](../README.md). The prediction scripts take no option for them; `python -m paths data.public_dgs_corpus.downloads` shows the folder in use.

## Results

Public DGS Corpus test — 9 documents, **14 annotated videos** of 17.

Every number on the test split in this README is in frames. Ours were scored as `score.py` scored up to commit 8513414, before IoU, `%` and mF1S moved to time, and are to be scored again in time when the test split is next scored.

`F1-ma`/`F1-mi` are frame-level F1 over O/B/I, macro/micro; `IoU` is pooled overlap; `%` is `#pred / #gold`, optimal at **1** either way; `mF1S` is matched-segment F1 ([`../metrics/`](../metrics/)). Models carry decoding thresholds as `(sign b/o, phrase b/o)`.

| | | Sign | | | | | Phrase | | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Model** | **Source** | **F1-ma** | **F1-mi** | **IoU** | **%** | **mF1S** | **F1-ma** | **F1-mi** | **IoU** | **%** | **mF1S** |
| *— paper reported results below —* | | | | | | | | | | | |
| M&J 2023 E1s (50/50, 50/50) | paper, Tab. 2 | 0.63 | — | 0.69 | 1.11 | — | 0.65 | — | 0.82 | 1.63 | — |
| M&J 2023 E4s (50/50, 50/50) | paper, Tab. 2 | 0.59 | — | 0.63 | 1.13 | — | 0.62 | — | 0.79 | 1.43 | — |
| M&J 2023 E1s\* (60/50, 90/90) | paper, Tab. 2 | — | — | 0.69 | 1.03 | — | — | — | 0.85 | 1.02 | — |
| M&J 2023 E4s\* (60/50, 80/80) | paper, Tab. 2 | — | — | 0.63 | 1.06 | — | — | — | 0.79 | 1.12 | — |
| Hands-On 2025 (n/r) | paper, Tab. II | 0.86 | — | 0.76 | 0.98 | — | — | — | — | — | — |
| 2026 E169, 50fps | [dist/2026](https://github.com/sign-language-processing/segmentation/blob/main/dist/2026/README.md) | — | — | 0.652 | — | — | — | — | 0.925 | — | — |
| *— our benchmark results below —* | | | | | | | | | | | |
| 2023 E1s (60/50, 90/90) | ours | 0.560 | 0.701 | 0.621 | 1.031 | 0.441 | 0.589 | 0.854 | 0.814 | 0.964 | 0.361 |
| 2023 E4s (60/50, 80/80) | ours | 0.553 | 0.695 | 0.620 | 1.074 | 0.429 | 0.593 | 0.858 | 0.817 | 1.073 | 0.376 |
| 2026 shipped (argmax, 50fps) | ours | 0.529 | 0.800 | 0.611 | 0.943 | 0.436 | 0.513 | 0.860 | 0.791 | 0.437 | 0.071 |
| *— our experimental results below —* | | | | | | | | | | | |
| `00_2026_baseline` | ours | 0.510 | 0.783 | 0.597 | 1.071 | 0.391 | 0.549 | 0.886 | 0.825 | **0.771** | **0.200** |

`*` marks the 2023 paper's tuned decoding, which moves only IoU and `%` — hence `—` for the decoding-independent F1. `F1-mi` and `mF1S` are unpublished by anyone.

**Hands-On** is the only follow-up on this corpus. See [`../literature/2025-hands-on/`](../literature/2025-hands-on/).

## Protocol

**The three dropped clips.** `1180022_b`, `1187154_a`, `1419122_a` are the unannotated partner in a two-signer conversation — those documents carry `Deutsche_Übersetzung` and `Lexem_Gebärde` tiers for one participant only. A person is on camera but is the listener, and every model correctly predicts almost nothing. With no gold and no prediction each scores ~1.0 throughout: sign IoU 0.679 across 17 against 0.611 across 14. `score.py --all-clips` restores the 17-video set. Upstream's 2026 eval independently drops the same three.

**What counts as a phrase.** The two codebases disagree:

| | phrase = | source |
|---|---|---|
| v2023 | first gloss → last gloss of a sentence | `data.py::build_classes_vectors` |
| 2026 | the `Deutsche_Übersetzung` tier's timeslots | `datasets/dgs/dataset.py:127` |

Sentence bounds are wider; the gloss extent sits inside them, trimming lead-in and trail-out. Phrase IoU against both, same predictions:

| Model | vs gloss extent (**benchmark**) | vs sentence bounds |
|---|---|---|
| 2023 E1s | 0.814 | 0.863 |
| 2023 E4s | 0.817 | 0.849 |
| 2026 | 0.792 | 0.922 |

We use the **2023 gloss extent** for every row in our benchmark table above.

**What a perfect model scores in time.** On DGS validation, whose gold lies on the 20 ms grid of its 50 fps videos, a model that predicts the frames of each gold span scores exactly 1.0 at 50 fps. At 25 fps, which has no frame on half of those instants, it scores sign IoU 0.929 and sign mF1S 0.927 ([`../metrics/`](../metrics/README.md#in-time)). No decoder gives that model, since a frame cannot be in two segments: a model whose labels equal the gold labels of the prediction files scores sign IoU 0.998 and sign mF1S 0.999 at 50 fps, because two touching signs lose the instant they share, and the float32 rule of those labels puts about 1 % of the bounds a frame off.

## Reproductions

### Moryossef & Jiang (2023)

`--all-clips` figures, since the paper scored all 17. This table, which compares our runs of the 2023 models with the paper, stays in frames on purpose: it follows the protocol of the paper, and its only purpose is to show that we run those models correctly. Its figures are those of `score.py --all-clips` in frames, as it scored up to commit 8513414.

| model | level | frame F1 | (paper) | IoU | (paper) |
|---|---|---|---|---|---|
| E1s | sign | 0.6378 | 0.63 | 0.6878 | 0.69 |
| E1s | phrase | 0.6615 | 0.65 | 0.8471 | 0.85 |
| E4s | sign | 0.5924 | 0.59 | 0.6280 | 0.63 |
| E4s | phrase | 0.6258 | 0.62 | 0.7902 | 0.79 |

IoU is compared against the tuned-decoding rows (E1s\*/E4s\*), which is what we run; frame F1 is decoding-independent.

`predict_2023.py` **drives the original v2023 code**. A few noted details:

- `tfds_dataset.py` imports **its own `pose_utils`**, not pose-format's — its `pose_hide_legs` zeroes eight leg points *and* their confidences. The same-named pose-format helper costs ~0.07 frame F1.
- **`pose-format` version matters**: v2023 pinned `>=0.3.2`, 0.9.0 changes the scores. `sas2023` pins 0.3.2.
- Two different golds: `floor(t * fps)` inclusive for IoU and `%`, `build_bio`'s walk (effectively `ceil`) for frame metrics.
- **Frame F1 compares argmax of raw probabilities against `build_bio` labels**, never decoded segments.
- Its macro F1 passes **no label set**, averaging only over present classes; `score.py` passes `labels=None` to match.
- `<cmdp:Task>Joke</cmdp:Task>` documents are dropped, taking the test split from 10 documents to 9.
- **Another dataset than DGS has no TFDS build**: how the script reads its clips is in its docstring, under "Another dataset".

### The 2026 model (unconfirmed)

[dist/2026](https://github.com/sign-language-processing/segmentation/blob/main/dist/2026/README.md) — CNN-UNet + RoPE transformer, trained on DGS Corpus 3.0.0-uzh-document, shipped as `dist/2026/model.safetensors`.

Reproduces under *its* protocol: `--phrase sentence` gives phrase IoU 0.922 against a published 0.925, same 14 clips. Sign is 0.611 against 0.652 either way (the sign definition never changed); the likeliest remaining difference is pose provenance — upstream reads a `poses_dir` of MediaPipe Holistic poses, we read the archived `.pose` downloads, and sign boundaries are the more extraction-sensitive level. Unconfirmed.

Metrics were checked against their `evaluate.py`: macro frame F1 with no label set, `segment_IoU` identical to our `global_iou`, argmax decoding, gold from BIO labels, mean over clips. Three corrections were needed, each a trap for the next model:

1. **It does not use TFDS** — its loader reads raw `.pose` and `.eaf` directly.
2. **fps.** The TFDS build baked in a 25fps downsample; the model publishes at 50. The 50fps originals were already in the download archive, keyed by `original_fname` in each `.INFO` sidecar — check there before rebuilding a config at ~144 GB and hours. Worth +0.06 sign IoU.
3. **Phrase definition**, above.

**IoU alone can mislead.** This model selects on IoU and reports nothing else. At phrase level it reaches 0.922 IoU with `%` at 0.437 — nearly the right frames from **under half** the segments, merging adjacent sentences. IoU cannot see this: one prediction spanning two gold phrases scores as well as two correct ones. Worth further manual investigation.
