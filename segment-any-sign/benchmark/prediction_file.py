"""The prediction file: what a `predict_*.py` script writes and `score.py` reads.

Its format is defined here, once: the record of a clip, the run-length encoding of its
frame labels, the order of the fields of a file, the name of a file, and how a file
written before its decoder was kept is read. What a model family does inside the loop
over the levels stays in its own script: the 2026 model decodes the argmax of its
labels with a decoder, the 2023 model its probabilities with thresholds, and they build
their gold differently.

A file is JSON: the fields of its head, the fields of its model family, `pipeline`, and
`clips`, one record for each clip (`new_record`), written with an indent of 2 (`text`). Frame
labels are kept in our ids (`O 0, B 1, I 2`), run-length encoded (`rle`).

Imports numpy and the standard library only, so that it imports in `sas2023`, where
`predict_2023.py` runs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def rle(values) -> list[list[int]]:
    """Run-length encode frame labels, so they fit in the JSON."""
    out: list[list[int]] = []
    for value in np.asarray(values).tolist():
        if out and out[-1][0] == value:
            out[-1][1] += 1
        else:
            out.append([int(value), 1])
    return out


def unrle(runs) -> np.ndarray:
    """Expand run-length encoded frame labels."""
    return np.concatenate([np.full(count, value, dtype=np.int64) for value, count in runs])


def new_record(clip_id, num_frames: int, fps, group: dict | None = None) -> dict:
    """The record of one clip, its levels still to fill, its fields in the order of a file.

    `fps` is the rate as the loader gives it; `group` (the SignSuisse annotator) only
    where the clip has one.
    """
    return {"id": clip_id, "num_frames": num_frames, "fps": fps,
            **({"group": group} if group is not None else {}),
            "gold_ms": {}, "gold": {}, "pred": {}, "gold_bio": {}, "pred_bio": {}}


def text(payload: dict) -> str:
    """The text of a prediction file that holds `payload`: JSON with an indent of 2."""
    return json.dumps(payload, indent=2)


def write(path: Path, head: dict, family_fields: dict, pipeline: str, clips: list) -> None:
    """Write a prediction file: `head` (dataset, split, model, checkpoint, thresholds), the
    fields of the model family, `pipeline` and `clips`, in that order."""
    path.write_text(text({**head, **family_fields, "pipeline": pipeline, "clips": clips}))


def progress_line(record: dict, started: float) -> str:
    """The line a prediction script prints for a clip it has predicted."""
    return (f"  {record['id']:<24} {record['num_frames']:>7} frames  "
            f"sign {len(record['pred']['sign']):>5}/{len(record['gold']['sign']):<5} "
            f"phrase {len(record['pred']['phrase']):>4}/{len(record['gold']['phrase']):<4} "
            f"({time.time() - started:.0f}s)")


def default_name(dataset: str, split: str, family: str) -> str:
    """The name of a file a prediction script writes without `--out`:
    `<set>_<split>_<family>.json`, where the Public DGS Corpus is `dgs`."""
    name = "dgs" if dataset == "dgs_corpus" else dataset
    return f"{name}_{split}_{family}.json"


def run_id(run_folder: str) -> str:
    """The experiment id of a run folder, `<id>-<date>`: the name without the date that
    upstream's training appends. One id names the run, its prediction files and its rows."""
    return run_folder.rsplit("-", 1)[0]


def run_file_name(dataset: str, run_folder: str) -> str:
    """The prediction file of a training run on one validation set: `<run id>.json` for the
    Public DGS Corpus, which the tables and `add_result_row.py` read, and
    `<set>_<run id>.json` for another set."""
    run = run_id(run_folder)
    return f"{run}.json" if dataset == "dgs_corpus" else f"{dataset}_{run}.json"


def decoder_named(payload: dict) -> str:
    """The decoder a file names; `upstream` for a file of `predict_2026.py` without the
    field, whose segments upstream's function made."""
    return payload.get("decode", "upstream")
