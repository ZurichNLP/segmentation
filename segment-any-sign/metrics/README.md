# Metrics

Scoring for the benchmark. Reimplemented rather than imported from `sign_language_segmentation`, so it stays independent of any one model: plain segment lists in, no torch, no training-loop coupling.

```python
from metrics import evaluate_level, aggregate

per_clip = [evaluate_level(pred, gold, num_frames) for pred, gold, num_frames in clips]
aggregate(per_clip)
# {'frame_f1': ..., 'frame_f1_micro': ..., 'iou': ..., 'percentage': ..., 'mf1s': ...}
```

`evaluate_level` scores in frames, and the benchmark does not use it: `score.py` computes IoU, `%` and mF1S in time ([In time](#in-time)).

The metric set of one clip comes from two functions, which every scorer calls: `frame_scores(pred_bio, gold_bio, labels)`, the frame F1 macro and micro of its labels, and `segment_scores(segments, segments_gold, length)`, its IoU, `%` and the counts of its mF1S. `score.py` calls `frame_scores` on the frame labels of the file, with `labels=None`, and `segment_scores` in time, on the grid of `on_time_grid`; validation during a run and `experiments/eval_youtube.py` in frames; `evaluate_level` is the two together.

Always go through `aggregate`: it averages the frame F1s, `iou` and `percentage` over clips (or the keys it is given: validation passes `iou` and `percentage` for the decoders other than that of the run), but aggregates `mf1s` **micro** by summing counts across the corpus. Averaging per-clip `mf1s` yourself gives a different, non-comparable number.

## The metrics

| | level | what it measures | source |
|---|---|---|---|
| `frame_f1` | frame | macro F1 over O/B/I — the paper's primary metric | M&J §4.4 |
| `frame_f1_micro` | frame | the same pooled across classes | diagnostic |
| `iou` | frame | overlap, pooled, no matching | M&J §4.4 |
| `percentage` | segment | `#pred / #gold`, optimal 1 | M&J §4.4 |
| `mf1s` | segment | matched segments clearing an IoU threshold | Renz et al. |

Those are the keys in the returned dict; the underlying functions are `global_iou` and `segment_percentage`.

They disagree deliberately, which is why all of them are reported:

- **`iou` is blind to grouping.** One prediction spanning two gold signs scores IoU 1.0; `percentage` (0.5) and `mf1s` expose it.
- **`frame_f1_micro` is blind to rare classes.** It equals frame accuracy, so a model that never predicts `B` still scores ~0.99 while `frame_f1` collapses to ~0.33. A sanity check on the macro figure, never a headline.

## mF1S: following Renz et al.

Verified against the paper ([arXiv 2011.12986](https://arxiv.org/abs/2011.12986)) and the code ([RenzKa/sign-segmentation](https://github.com/RenzKa/sign-segmentation), `eval.py::get_sign_metric`). The rule: copy their choices, including arbitrary ones, and deviate only for an outright bug.

**Copied** — *segment level* (frame labels become segments first, then matching and counting happen over segments); thresholds 0.40–0.75 step 0.05; *greedy* one-to-one matching, largest IoU first, dropping that row and column (not optimal — an optimal assignment would inflate our scores relative to theirs); strict `>` against the threshold; *micro* aggregation across the corpus.

In the greedy matching a tie goes to the earlier gold segment, then to the earlier predicted one. `greedy_match` sorts the pairs once rather than searching the matrix again after each pair; [`tests/test_segmentation.py`](../tests/test_segmentation.py) keeps the first loop and checks that the list it returns is the same, bit for bit.

**One deviation, for a real bug** — their union is the enclosing span (`max(end) - min(start)`) with the intersection never clamped, so disjoint segments get a *negative* IoU. We use `len_a + len_b - intersection`, clamped at zero. This cannot move mF1S: those pairs fail every threshold either way.

Their **exclusive-end** convention is *not* a bug and is left alone — their segments end one past the last frame, so `end - start` is correct there. Ours are inclusive, hence `end - start + 1`.

## Not carried over from `sign_language_segmentation`

- **`segment_f1`** computed `(p*r)/(p+r)` — half of an F1. `mf1s` replaces it.
- **`segment_percentage`** is in the paper but was dropped upstream; restored.
- **`hm_IoU`** is upstream but not in the paper, so comparable to nothing published. Derivable from the two IoU columns if ever wanted.

## Decoders

A model gives one label for each frame, and the segment metrics need segments. A decoder makes that step, and [`decoders.py`](decoders.py) holds them all: every script that decodes takes one from there, by name.

| name | class | rule |
|---|---|---|
| `b-honouring` | `BHonouring` | a segment opens only on a B (`bio_to_segments`); a run of I without a B gives no segment |
| `b-ignoring` | `BIgnoring` | any run of labels that are not O is one segment; B is not read |
| `i-runs-kept` | `IRunsKept` | a B opens a segment and closes the one that is open, where a run of B is one boundary; an O closes it; and a run of I without a B is a segment too |

`iou`, `percentage` and `mf1s` depend on the decoder; the two frame F1s do not. `2023` and `upstream` are the earlier names of the first two, and are still read. `choose_decoder` is the order in which a decoder is found: the name given in that run, then the name stored with the model, then `b-honouring`.

## In time

The benchmark computes IoU, `%` and mF1S in time, so that every model runs at its own frame rate and is scored against the same gold ([`../benchmark/`](../benchmark/README.md#rules)). `on_time_grid` turns the segments of one clip into what the functions above take:

- The gold is each annotated span in milliseconds, as the prediction file keeps it (`gold_ms`). Both ends are included: the annotated end instant counts as part of the sign, so two signs that touch share that instant. Two gold spans with the same start and the same end count once.
- A predicted frame `n` is the instant `n / fps`, and a predicted segment of frames `s..e` runs from the instant of `s` to the instant of `e`.
- A span `[x, y]` covers the time from `x` to `y + 1` ms: one millisecond, the unit of the annotation, for its last instant. A segment of one frame is 1 ms long, and at 50 fps a segment of `k` frames is `20 (k - 1) + 1` ms.
- The arithmetic is exact. The frame rate is an integer or a fraction such as `"30000/1001"`, never a float with decimals. The grid is in `1/D` ms, `D` the least common denominator of the bounds (1 at 25 and 50 fps, 3 at 24 fps), so every bound is an integer and `global_iou`, `segment_percentage` and `segment_counts` apply unchanged. An IoU is the float of two integers, and compares with the thresholds exactly.

So a model that predicts the frames of each gold span scores exactly 1.0 when every gold bound is the instant of one of its frames, and less where a bound falls between two of them. No decoder gives that model where two signs touch, since a frame cannot be in two segments. Two predicted segments that touch, as BIO labels give consecutive signs, leave the `1000 / fps - 1` ms between their frames uncovered. What these give on DGS validation is in [`../benchmark/`](../benchmark/README.md#protocol). Frame F1 stays on each model's own frames and labels, and is not comparable between frame rates. The validation during training ([`../experiments/validation_metrics.py`](../experiments/validation_metrics.py)) and [`../experiments/eval_youtube.py`](../experiments/eval_youtube.py) compute IoU, `%` and mF1S in frames.

## Conventions

A segment is `{"start": int, "end": int}` in **frames**, both bounds **inclusive** (length `end - start + 1`); on the grid of `on_time_grid` the same functions take units of `1/D` ms instead. BIO labels are `0 = O`, `1 = B`, `2 = I`. Out-of-range segments are clipped, not rejected.

Upstream's 2026 model labels a frame `UNK 0, O 1, B 2, I 3` and calls the phrase level `sentence`. [`labels.py`](labels.py) holds the two tables that turn its labels and level names into ours, `BIO_2026_TO_OURS` and `LEVELS`, and every script that reads that model's output imports them from there.

| edge case | behaviour |
|---|---|
| no gold, no prediction | iou 1.0, percentage 1.0, mf1s 1.0 |
| no gold, some prediction | iou 0.0, mf1s 0.0, percentage = **count** of predictions |
| some gold, no prediction | iou 0.0, mf1s 0.0, percentage 0.0 |

The middle row is the no-signer case from the proposal: `percentage` returns a count rather than dividing by zero, so it is a count and not a ratio there.

## The table this feeds

Sign and phrase level kept separate, as in Table 1 of the 2023 paper. Most datasets support only one level — the Public DGS Corpus is the exception. Cells for an unsupported level are **blank, not zero**: no annotation is not a score of zero.

## Tests

```bash
conda activate sas && cd segment-any-sign && pytest tests/
```

This runs every test of the project, not only the tests of the metrics. The metric tests are [`tests/test_segmentation.py`](../tests/test_segmentation.py), 73 tests: each metric's definition and edge cases, the disagreements above, greedy-versus-optimal matching, `greedy_match` against its first loop, kept in the test file, on random matrices of eight kinds, on empty input that is not 2-D and on a matrix of 100 × 100 with many ties, and that both raise on input that is neither 2-D nor empty, micro-versus-macro aggregation, inclusive-bound arithmetic, and `on_time_grid` on cases written by hand: a perfect model, a span annotated twice, a segment of one frame, signs that touch, frame rates that are not integers, an IoU equal to a threshold, and the unit. The gold times are tested in [`tests/test_gold_times.py`](../tests/test_gold_times.py): `metrics.whole_ms`, which writes them; that the times of every committed prediction file give its gold in frames; that a SignSuisse file has no phrase gold; and a model that predicts the frames of each gold span, on the validation gold: exactly 1.0 at 50 fps, below 1 at 25 fps, where it misses the instants between its frames, and on SignSuisse the inner-frame oracle row of [`../experiments/`](../experiments/README.md#zero-shot-on-signsuisse-dsgs), which a model of the nearest frames scores above. The decoders are tested in [`tests/test_decoders.py`](../tests/test_decoders.py): each one on short sequences written by hand, `i-runs-kept` against its definition, `b-ignoring` against the function of the upstream package, the names, and every committed prediction file against the decoder it names; a file of the 2023 model, decoded with thresholds, must name none. How each script takes its decoder is tested in [`tests/test_decoder_use.py`](../tests/test_decoder_use.py): the order (`--decode`, the model, `b-honouring`), the name kept in a checkpoint, and that no file outside `metrics/` names one of the two decoding functions, `bio_to_segments` and `likeliest_probs_to_segments`, in its code. The other files of [`tests/`](../tests/) test the record of the code a run started from, the paths file, the locations the loaders read, the clips and gold spans the DGS loader gives a prediction script (`benchmark_clips`), the SignSuisse loader (gold, annotator, exact rate, split and clips), a SignSuisse clip predicted by `predict_2026.py` at its exact rate, the DGS options that script refuses with another dataset the phrase spans `predict_2023.py` refuses and the exact rate it gives the pose of a clip, the ids picked by hash for a split (`hash_pick`, and the YouTube dev set), where a training run writes, the mean row of `score.py`, its `--where` and its refusal of a file without gold times, the summary page of `experiments/`, and that no absolute path is written in project code.

- [`tests/test_fps_augment.py`](../tests/test_fps_augment.py) tests that a training window of `experiments/fps_augment.py` is upstream's where no trick of ours applies: without resampling, and at the native rate on a video of whole tiles, under the label rule `train.py` installs for a run.
- [`tests/test_masked_model.py`](../tests/test_masked_model.py) tests that the model with padding masked (`experiments/masked_model.py`) computes a batch without padding exactly as upstream's model does, in eval and in training mode, on one chunk and on two.
- [`tests/test_train_and_predict.py`](../tests/test_train_and_predict.py) tests that training and prediction agree on one clip, upstream's example pose with gold written by hand: the labels validation builds for it are the `gold_bio` that `predict_2026.py` writes for it; and that validation, which scores in frames, logs for a clip at 1000 fps, where frames are milliseconds, the values `score.py` gives it in time, with each decoder; and that the pose and the times of a validation item are what `predict_2026.prepare` gives a model, velocity on and off.
- [`tests/test_loss.py`](../tests/test_loss.py) tests that our copy of upstream's loss, `ValidationMetricsModel.step`, gives upstream's loss exactly where nothing of ours applies: both levels supervised, no class weights, no padding, Dice term on.
- [`tests/test_predict_2026.py`](../tests/test_predict_2026.py) tests two functions of `predict_2026.py` that every user of the 2026 model shares: `takes_velocity`, and `gold_labels` against the gold of every committed file of that script.
- [`tests/test_corpus_facts.py`](../tests/test_corpus_facts.py) tests that `train.py` reads the facts of a corpus from the adapter of its dataset, not from its name: the loader and folder a run records, the levels of `--levels auto`, the data report, and the script that scores a run when training ends; that a YouTube run without `--max-steps` gets the default of every dataset; and that the names of `--datasets` and `--val-datasets` are read without the spaces around them.
- [`tests/test_clip_scores.py`](../tests/test_clip_scores.py) tests `frame_scores` and `segment_scores` against the metric functions called one by one.
- [`tests/test_validation_averages.py`](../tests/test_validation_averages.py) tests that validation during a run averages the values of its clips with `aggregate`, bit for bit, for the decoder of the run and for the other decoders, on values whose sum divided by their number is not their `np.mean`.
- [`tests/test_prediction_file.py`](../tests/test_prediction_file.py) tests the format of a prediction file (`benchmark/prediction_file.py`): the run-length encoding, the order of the fields of a record, the names of the files, and the decoder of a file that names none.
- [`tests/test_v2023_model.py`](../tests/test_v2023_model.py) tests that the weights of a 2023 model are written from the tag `v2023` when they are missing, and left as they are when they are there, and that a write stopped before its rename leaves no file under the name.
- [`tests/test_dgs_filters.py`](../tests/test_dgs_filters.py) tests the filters both routes of the DGS loader apply: the excluded documents, which must be upstream's, the jokes, and the sentences kept for a signer.
- [`tests/test_upstream_names.py`](../tests/test_upstream_names.py) tests that upstream's package still holds each name `train.py` replaces while a run trains, and that the function of upstream that must read it names it.
- [`tests/test_newest_checkpoint.py`](../tests/test_newest_checkpoint.py) tests that the checkpoints of a run folder are ordered by time, not by name.
- [`tests/test_reference_rows.py`](../tests/test_reference_rows.py) tests that every reference row of the figures names a committed validation file.
- [`tests/test_decoder_texts.py`](../tests/test_decoder_texts.py) tests that every decoder has its rule, that the caption of the figures says it, and that the help of `--decode` of each script names every decoder with its rule and its earlier names.
- [`tests/test_subtitles.py`](../tests/test_subtitles.py) tests the subtitle cues `parse_vtt` reads for YouTube-SL-25: their text, their time order, and that a cue kept ends after it starts.
- [`tests/test_velocity_key.py`](../tests/test_velocity_key.py) tests that a run keeps `--velocity` in its checkpoints, that `load_checkpoint` reads it from a checkpoint and from an export, and that `takes_velocity` takes it, falls back on `pose_dims` for a model that keeps none, and refuses a kept value that `pose_dims` contradicts, also in `eval_youtube.py`, before its first clip.
- [`tests/test_loaders_and_adapters.py`](../tests/test_loaders_and_adapters.py) tests what every loader and every adapter share: one split vocabulary, an unknown split refused, one shape of a clip, the one constructor of an adapter, and that every adapter module registers its dataset.

The full run needs the `sas` environment, where no test is skipped. Outside it the tests need pytest, numpy, scikit-learn and pyyaml. A test that needs any other package is skipped when that package is not installed, and `pytest tests/ -rs` names the package. pyyaml is needed by every test, also by the metric tests when they are run alone with `pytest tests/test_segmentation.py`: [`tests/conftest.py`](../tests/conftest.py) gives each test a paths file of its own, and writes it with pyyaml.

On the login node of the UZH cluster the memory of a process is limited (`ulimit -v`), and there `import torch` fails with `libtorch_cpu.so: failed to map segment from shared object`. So `pytest tests/` fails every test that imports torch, six tests in [`tests/test_locations.py`](../tests/test_locations.py) and [`tests/test_train_outputs.py`](../tests/test_train_outputs.py): the first with that message, the others with "`torch` can only be initialized once per process". It is not a fault of the code under test. With one thread for the numeric libraries torch loads and all tests pass:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest tests/
```
