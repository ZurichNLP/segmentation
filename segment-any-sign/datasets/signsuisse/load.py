"""SignSuisse (DSGS): the annotated example sentences, their gold and their split.

The clips are the example sentences of the two DSGS test files of the corpus
(`TEST_FILES`). Each was segmented at the sign level by one annotator, in the tier
`SIGN_MANUAL` of `example_segmentation/manual/<id>.eaf`, whose attribute
`ANNOTATOR` names who. Nothing is annotated at the phrase level, so a clip's phrase
spans are empty.

Gold spans come in seconds, the ELAN milliseconds divided by 1000, as the DGS loader
gives them: a prediction script builds its frame labels from them, and keeps them in
the whole milliseconds of the annotation (`metrics.whole_ms`), against which IoU, `%`
and mF1S are computed.

A clip's frame rate is the exact rate of its video, read with PyAV: an int, or the
string `"p/q"` when it is not a whole number, which a prediction file can hold and
`metrics.on_time_grid` reads exactly. The pose header is not used for it, since it
rounds a rate that is not a whole number. A clip whose video is missing stops with an
error that names the clip and the file.

The split: `VALIDATION_PER_ANNOTATOR` clips of each annotator for validation, chosen by
`datasets.splits.hash_pick` with the salt `SALT`, and the other clips for test. There
is no training split: nothing is trained on this corpus.

`benchmark_clips` gives a prediction script each clip with its pose; `clip_specs`
gives a training adapter the same clips with the path of the pose, unread.

Every file is inside the folder `data.signsuisse.root` of the paths file. pympi, PyAV
and pose-format are imported inside the functions that use them, so importing this
module reads no data and needs none of them.
"""

from __future__ import annotations

import csv
from pathlib import Path

import paths
from datasets.splits import hash_pick

# inside the Signsuisse folder, the key `data.signsuisse.root` of the paths file
POSE_FOLDER = "example_mediapipe"
VIDEO_FOLDER = "example_videos"
GOLD_FOLDER = "example_segmentation/manual"

# The DSGS test set: two translation-direction files whose id sets are disjoint,
# 250 + 250 = 500 example sentences. example_mediapipe holds 18k poses for the
# whole corpus, so this restriction is what keeps us on the evaluation set.
TEST_FILES = ["metadata_test_de_dsgs.csv", "metadata_test_dsgs_de.csv"]
EXPECTED_N = 500

# the tier of the sign annotation, which run_2023_segmentation.py creates empty
SIGN_MANUAL_TIER = "SIGN_MANUAL"

VALIDATION_PER_ANNOTATOR = 50
SALT = "signsuisse_"


def load_test_examples(data_dir: Path) -> dict[str, dict[str, str]]:
    """The 500 DSGS test examples: id -> {entry, german}.

    `name` is the lexicon headword (the sign the example illustrates) and
    `example` the German sentence; both go into the ELAN file as reference tiers
    for annotators. Uses the stdlib csv module rather than pandas to keep the
    2023 env minimal.
    """
    rows: dict[str, dict[str, str]] = {}
    total = 0
    for name in TEST_FILES:
        path = data_dir / name
        if not path.exists():
            raise SystemExit(f"missing metadata file: {path}")
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                total += 1
                rows[row["id"]] = {"entry": row.get("name", ""), "german": row.get("example", "")}

    if len(rows) != total:
        raise SystemExit(f"expected disjoint id sets, found {total - len(rows)} duplicates")
    if len(rows) != EXPECTED_N:
        raise SystemExit(f"expected {EXPECTED_N} DSGS test ids, found {len(rows)}")
    return rows


def gold(clip_id: str) -> tuple[list[dict], str]:
    """The sign spans of a clip, in seconds and in time order, and who annotated them."""
    import pympi

    eaf = pympi.Elan.Eaf(str(paths.data("signsuisse.root") / GOLD_FOLDER / f"{clip_id}.eaf"))
    spans = sorted((start, end) for start, end, *_ in
                   eaf.get_annotation_data_for_tier(SIGN_MANUAL_TIER))
    return ([{"start_time": start / 1000, "end_time": end / 1000} for start, end in spans],
            eaf.tiers[SIGN_MANUAL_TIER][2]["ANNOTATOR"])


def rate(clip_id: str) -> int | str:
    """The exact frame rate of a clip's video: an int, or `"p/q"` when it is not whole."""
    import av

    video = paths.data("signsuisse.root") / VIDEO_FOLDER / f"{clip_id}.mp4"
    if not video.exists():
        raise FileNotFoundError(f"clip {clip_id}: no video at {video}, which gives the "
                                f"exact frame rate of the clip")
    with av.open(str(video)) as container:
        value = container.streams.video[0].average_rate
    return value.numerator if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def split_ids(split: str) -> list[str]:
    """The sorted ids of `validation` or `test`; see the module's docstring."""
    if split not in ("validation", "test"):
        raise ValueError(f"SignSuisse has the splits validation and test, not {split!r}")
    ids = sorted(load_test_examples(paths.data("signsuisse.root")))
    annotator = {clip_id: gold(clip_id)[1] for clip_id in ids}
    validation = hash_pick(ids, annotator.__getitem__, VALIDATION_PER_ANNOTATOR, SALT)
    return sorted(validation if split == "validation" else set(ids) - validation)


def clip_specs(split: str):
    """Yield the clips of a split without reading their poses, as a training adapter reads them.

    Keys: `id`, `pose_path` (`example_mediapipe/<id>.pose`), `fps` (`rate`), and
    `spans`, whose `sign` spans are those of `gold` and whose `phrase` spans are
    empty. Plus `group`: `{"annotator": ...}`.
    """
    for clip_id in split_ids(split):
        spans, annotator = gold(clip_id)
        yield {"id": clip_id,
               "pose_path": str(paths.data("signsuisse.root") / POSE_FOLDER / f"{clip_id}.pose"),
               "fps": rate(clip_id), "spans": {"sign": spans, "phrase": []},
               "group": {"annotator": annotator}}


def benchmark_clips(split: str):
    """Yield the clips of a split, as a prediction script reads them.

    The keys of `benchmark_clips` of `public_dgs_corpus/load.py`: `id`, `pose` (the
    raw pose of the clip's `pose_path`), `fps` and `spans`, as `clip_specs` gives
    them. Plus `group`.
    """
    from pose_format import Pose

    for spec in clip_specs(split):
        with open(spec["pose_path"], "rb") as handle:
            pose = Pose.read(handle.read())
        yield {"id": spec["id"], "pose": pose, "fps": spec["fps"], "spans": spec["spans"],
               "group": spec["group"]}
