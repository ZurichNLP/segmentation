"""Score prediction files and print the benchmark table.

Stage 2 of 2. Reads the JSON written by a `predict_*.py` script and applies
[`../metrics/`](../metrics/). Kept separate from inference so that changing a
metric only means re-scoring, never re-running a model.

Environment: **`sas`** — this needs only numpy and scikit-learn, no torch and no
TensorFlow.

    conda activate sas
    python benchmark/score.py benchmark/predictions/*.json
    python benchmark/score.py benchmark/predictions/*.json --per-clip

By default only clips carrying gold annotation are scored. Pass `--all-clips` for
the clip set of the 2023 paper, all 17 test clips.

IoU, `%` and mF1S are computed in time ([`../metrics/`](../metrics/README.md#in-time)):
against the gold spans as annotated, in milliseconds, which every prediction file
keeps (`gold_ms`), the same gold for every model, with predicted frame n at the
instant n / fps. Frame F1 compares the stored labels of the model's own frames, so
it is not comparable between frame rates. A file without `gold_ms` is refused.

A prediction file stores the segments its model was decoded into, and those are
what is scored. `--decode NAME` scores the stored frame labels instead, decoded
again with that decoder of [`../metrics/decoders.py`](../metrics/decoders.py), so
one file serves every decoder. The file is not changed, and the row names the
decoder. Frame F1 is the same either way: it never reads segments.

    python benchmark/score.py experiments/predictions/05_dgs_w1-5-1_s42.json --decode i-runs-kept

`--decode` is for a file whose segments were decoded from its stored labels, as
`predict_2026.py` writes them. A file whose `thresholds` are not empty is
refused: `predict_2023.py` decodes its segments from the probabilities with
thresholds and stores only the argmax as labels, so decoding those labels would
score another model than the one the file is the row of.

`--mean` adds the mean of the files as one more row, from their unrounded values,
rounded once: the row of an experiment run with several seeds, labelled with the
run's name, for example `06_dgs_control (mean of 3)`. It stops with an error unless
the files, two or more, are seeds of one run: each model name ends in a different `_s<seed>`, and
the name without it, the dataset, split, thresholds and decoder are the same.

    python benchmark/score.py experiments/predictions/06_dgs_control_s4{2,3,4}.json --mean

`--where KEY=VALUE` scores only the clips whose `group` holds KEY with the value
VALUE, for every file and for the mean row: a SignSuisse clip keeps its annotator
there, so `--where annotator=JV` gives the rows of the clips of one annotator. The
table is headed by the condition, and each row of `--out` keeps it under `where`. A
file in which no clip meets it stops the scoring with a message that names it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from metrics import LEVELS as LEVEL_NAMES
from metrics import (aggregate, decoder_names, frame_f1,  # noqa: E402
                     frame_f1_micro, get_decoder, global_iou, mf1s_from_counts,
                     on_time_grid, segment_counts, segment_percentage)

LEVELS = tuple(LEVEL_NAMES.values())  # ours: sign, phrase
COLUMNS = ("frame_f1", "frame_f1_micro", "iou", "percentage", "mf1s")
HEADERS = {"frame_f1": "F1-ma", "frame_f1_micro": "F1-mi", "iou": "IoU",
           "percentage": "%", "mf1s": "mF1S"}  # the header of each column
SEED = re.compile(r"_s(\d+)$")  # the seed at the end of a model name


def unrle(runs) -> np.ndarray:
    """Expand run-length encoded frame labels."""
    return np.concatenate([np.full(count, value, dtype=np.int64) for value, count in runs])


def predicted_segments(clip: dict, level: str, decoder=None) -> list:
    """The predicted segments of a clip at one level.

    Without a decoder, the segments stored in the file. With one, the stored
    frame labels decoded again: what `--decode` asks for.
    """
    if decoder is None:
        return clip["pred"].get(level, [])
    if "pred_bio" not in clip:
        raise SystemExit(
            f"clip {clip.get('id')} has no frame labels to decode; re-run the predict step")
    return decoder.decode(unrle(clip["pred_bio"][level]))


def score_clip(clip: dict, level: str, decoder=None) -> dict:
    """Metrics for one clip at one level.

    Frame F1 comes from the stored per-frame labels, on the model's own frames:
    gold as the prediction script built it, prediction from the argmax of the
    probabilities, as the 2023 code scored it. It is not comparable between frame
    rates.

    IoU, `%` and mF1S come from the predicted segments against the gold spans as
    annotated, in milliseconds (`gold_ms`), computed in time
    (`metrics.on_time_grid`). `mf1s` is the value of this clip alone, for
    `--per-clip`; the table sums `mf1s_counts` over the corpus instead.

    Prediction files must carry frame labels. Deriving them from the decoded
    segments instead would silently compute a different quantity, so that is an
    error rather than a fallback.

    `decoder` replaces the stored segments by the stored labels decoded again
    (`predicted_segments`). The frame metrics do not move with it.
    """
    pred = predicted_segments(clip, level, decoder)

    if "gold_bio" not in clip or "pred_bio" not in clip:
        raise SystemExit(
            f"clip {clip.get('id')} has no frame labels; re-run the predict step")

    gold_bio, pred_bio = unrle(clip["gold_bio"][level]), unrle(clip["pred_bio"][level])
    # labels=None reproduces the 2023 evaluation, which called sklearn without a
    # label set and so averaged only over classes present. A clip with no
    # annotation, predicted empty, scores 1.0 rather than 0.33 — worth 0.12 on
    # the DGS test mean.
    result = {"frame_f1": frame_f1(pred_bio, gold_bio, labels=None),
              "frame_f1_micro": frame_f1_micro(pred_bio, gold_bio, labels=None)}

    pred, gold, length = on_time_grid(pred, clip["fps"], clip["gold_ms"].get(level, []))
    result["iou"] = global_iou(pred, gold, length)
    result["percentage"] = segment_percentage(pred, gold)
    result["mf1s_counts"] = segment_counts(pred, gold)
    result["mf1s"] = mf1s_from_counts(result["mf1s_counts"])
    return result


def selected(clips: list[dict], where: tuple[str, str] | None, path: Path) -> list[dict]:
    """The clips of a file whose `group` holds the key `where[0]` with the value `where[1]`.

    Every clip when `where` is None. None of them is an error that names the file: a
    misspelt key or value would otherwise score an empty set.
    """
    if where is None:
        return clips
    key, value = where
    kept = [clip for clip in clips if clip.get("group", {}).get(key) == value]
    if not kept:
        raise SystemExit(f"{path}: no clip has {key}={value} in its `group`")
    return kept


def score_file(path: Path, annotated_only: bool = True, decoder=None,
               where: tuple[str, str] | None = None) -> dict:
    """Score one prediction file, per level.

    `decoder` is a decoder of `metrics.decoders`, or None for the segments stored
    in the file. The row says which under `decode`: the name of the decoder, or
    None. With a decoder, a file whose `thresholds` are not empty stops the
    scoring with a message that names it: its labels are not what its segments
    were decoded from.

    A file whose clips do not all hold `gold_ms` stops the scoring with a message
    that names it: IoU, `%` and mF1S are computed against those times.

    `where`, a key and a value, scores only the clips of `selected`, and the row
    keeps it, as `KEY=VALUE`; the row of a call without it has no such entry.

    `annotated_only` (the default) drops clips with no gold at that level. Three
    of the 17 DGS test clips are the unannotated partner in a two-signer
    conversation: no gold, and every model correctly predicts nothing, so each
    scores ~1.0 on every metric and lifts the mean without testing anything.

    Dropping them is what the 2026 upstream eval does at the dataset level. The
    2023 evaluation kept them, so the clip set of that paper needs
    `annotated_only=False` — see README.md.
    """
    payload = json.loads(path.read_text())
    clips = selected(payload["clips"], where, path)
    if decoder is not None and payload.get("thresholds"):
        raise SystemExit(
            f"{path}: --decode cannot be used on this file. Its `thresholds` are not "
            f"empty, so its segments were decoded from probabilities with thresholds, "
            f"and its stored labels are only the argmax: decoding them again would "
            f"score another model than the one this file is the row of. Score it "
            f"without --decode.")
    if any("gold_ms" not in clip for clip in clips):
        raise SystemExit(
            f"{path}: a clip holds no gold times (`gold_ms`), against which IoU, `%` "
            f"and mF1S are computed. The file was written before prediction files "
            f"kept them: re-run the predict step.")

    results = {}
    for level in LEVELS:
        scored = [clip for clip in clips
                  if clip["gold_ms"].get(level) or not annotated_only]
        # A level no clip annotates stays out of the table entirely, blank
        # rather than zero.
        if not any(clip["gold_ms"].get(level) for clip in clips):
            results[level] = None
            continue
        results[level] = aggregate([score_clip(clip, level, decoder) for clip in scored])

    return {
        "model": payload.get("model", path.stem),
        "decode": decoder.name if decoder is not None else None,
        "stored_decode": payload.get("decode"),  # the decoder the file names
        "dataset": payload.get("dataset", "?"),
        "split": payload.get("split", "?"),
        "thresholds": payload.get("thresholds", {}),
        "clips": len(clips),
        "annotated_only": annotated_only,
        **({"where": "=".join(where)} if where is not None else {}),
        "levels": results,
    }


def mean_row(rows: list[dict]) -> dict:
    """The mean of scored files as one more row: the row of a run with several seeds.

    The files must be seeds of one run, two or more: each model name ends in
    `_s<seed>`, with a different seed in each file, and the name without it, the
    dataset, split, thresholds and decoder (`--decode`, or else the one the file
    names) are the same; otherwise it stops with an error. Each value is the mean of
    the files' unrounded values, so the table rounds it once; the mean of the rounded
    rows can differ in the last digit.
    """
    def run(row):
        decoder = row["decode"] or row["stored_decode"]
        return (SEED.sub("", row["model"]), row["dataset"], row["split"],
                json.dumps(row["thresholds"], sort_keys=True),
                get_decoder(decoder).name if decoder else None)
    runs = {run(row) for row in rows}
    seeds = [SEED.search(row["model"]) for row in rows]
    if len(rows) < 2 or len(runs) > 1 or not all(seeds) or len({seed.group(1) for seed in seeds}) < len(rows):
        raise SystemExit("--mean takes the files of one run with several seeds: each model name "
                         "ends in _s<seed>, with a different seed in each file, and the name "
                         "without it, the dataset, split, thresholds and decoder are the same. "
                         "These files are of " + "; ".join(sorted(map(str, runs)))
                         + ", with the models " + ", ".join(row["model"] for row in rows))
    levels = {level: None if rows[0]["levels"][level] is None
              else {m: float(np.mean([row["levels"][level][m] for row in rows])) for m in COLUMNS}
              for level in LEVELS}
    return {**rows[0], "model": f"{runs.pop()[0]} (mean of {len(rows)})", "levels": levels}


def model_label(row: dict) -> str:
    """Model name carrying its decoding thresholds, e.g. `2023 E4s (60/50, 80/80)`.

    The thresholds belong to the model rather than to a level group — they differ
    per level (the tuned phrase pair is 90/90 for E1s but 80/80 for E4s) and the
    scores move with them, so a row is not interpretable without them. Written as
    `sign, phrase` in that order; a level the dataset does not annotate is
    omitted.

    When the stored labels were decoded again (`--decode`), the name of that
    decoder follows in brackets, e.g. `05_dgs_w1-5-1_s42 [i-runs-kept]`, so that
    such a row is never read as the stored segments of the file.
    """
    pairs = [f"{p[0]:g}/{p[1]:g}" for level in LEVELS
             if row["levels"].get(level) and (p := row["thresholds"].get(level))]
    label = f"{row['model']} ({', '.join(pairs)})" if pairs else row["model"]
    return f"{label} [{row['decode']}]" if row.get("decode") else label


def format_table(rows: list[dict]) -> str:
    """One row per model, with Sign and Phrase as column groups.

    Laid out like Table 2 of the 2023 paper, which groups the levels side by side
    rather than stacking them, so models are compared at a glance. Both frame F1
    averagings are named in full — `F1-ma` / `F1-mi` — because "acc" hid that the
    micro figure is the same metric under a different averaging.
    """
    labels = [model_label(row) for row in rows]
    name_width = max([len("model")] + [len(label) for label in labels])

    group = " ".join(f"{HEADERS[m]:>6}" for m in COLUMNS)
    width = len(group)
    head1 = f"{'model':<{name_width}} {'dataset':<18} {'split':<5} │ " \
            f"{'Sign'.center(width)} │ {'Phrase'.center(width)}"
    head2 = f"{'':<{name_width}} {'':<18} {'':<5} │ {group} │ {group}"
    rule = "─" * len(head1)

    lines = [rule, head1, head2, rule]
    for row, label in zip(rows, labels):
        cells = []
        for level in LEVELS:
            values = row["levels"].get(level)
            if values is None:
                # the dataset does not annotate this level: blank, not zero
                cells.append(" ".join(f"{'—':>6}" for _ in COLUMNS))
                continue
            cells.append(" ".join(f"{values[m]:>6.3f}" for m in COLUMNS))
        lines.append(f"{label:<{name_width}} {row['dataset']:<18} "
                     f"{row['split']:<5} │ {cells[0]} │ {cells[1]}")
    lines.append(rule)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--per-clip", action="store_true",
                        help="also print each clip, worst mF1S first")
    parser.add_argument("--all-clips", action="store_true",
                        help="also score clips with no gold at that level: the "
                             "clip set of the 2023 paper, which included them; "
                             "the default drops them (14 of 17 DGS test clips)")
    parser.add_argument("--decode", default=None, choices=decoder_names(aliases=True),
                        help="decode the stored frame labels again with this "
                             "decoder and score those segments, in place of the "
                             "segments stored in the file. Not given: the stored "
                             "segments. '2023' and 'upstream' are the earlier "
                             "names of b-honouring and b-ignoring. A file with "
                             "thresholds, as the 2023 models have, is refused")
    parser.add_argument("--mean", action="store_true",
                        help="also print the mean of the files: one row of their "
                             "unrounded values, rounded once. The row of an "
                             "experiment run with several seeds")
    parser.add_argument("--where", default=None, metavar="KEY=VALUE",
                        help="score only the clips whose `group` holds KEY with the "
                             "value VALUE, e.g. annotator=JV for the SignSuisse clips "
                             "of one annotator")
    parser.add_argument("--out", type=Path, default=None, help="write results as JSON")
    args = parser.parse_args()
    if args.where is not None and "=" not in args.where:
        parser.error(f"--where takes KEY=VALUE, not {args.where!r}")
    where = tuple(args.where.split("=", 1)) if args.where is not None else None

    decoder = get_decoder(args.decode) if args.decode else None
    rows = [score_file(path, annotated_only=not args.all_clips, decoder=decoder, where=where)
            for path in args.predictions]
    if args.mean:
        rows.append(mean_row(rows))
    if where is not None:
        print(f"clips whose group holds {args.where}")
    print(format_table(rows))

    if args.per_clip:
        for path in args.predictions:
            payload = json.loads(path.read_text())
            print(f"\nper clip — {payload.get('model', path.stem)}"
                  + (f" [{decoder.name}]" if decoder else ""))
            scored = []
            for clip in selected(payload["clips"], where, path):
                if not clip["gold_ms"].get("sign"):
                    continue
                result = score_clip(clip, "sign", decoder)
                # true positives with the misses are the gold spans, with the false ones the segments
                tp, fp, fn = result["mf1s_counts"][0].tolist()
                scored.append((result["mf1s"], clip["id"], result, tp + fn, tp + fp))
            for mf1s_value, clip_id, result, n_gold, n_pred in sorted(scored):
                print(f"  {clip_id:<22} gold {n_gold:>5} pred {n_pred:>5}  "
                      f"F1 {result['frame_f1']:.4f}  IoU {result['iou']:.4f}  "
                      f"%={result['percentage']:.2f}  mF1S {mf1s_value:.4f}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
