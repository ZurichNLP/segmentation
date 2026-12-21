"""What every dataset adapter of ours shares, on top of upstream's base.

An adapter registers a corpus with upstream's `register_dataset`, so that
`train.py` can train or validate on it ([`dgs_dataset.py`](dgs_dataset.py),
[`youtube_dataset.py`](youtube_dataset.py),
[`signsuisse_dataset.py`](signsuisse_dataset.py)). Upstream's
`BaseSegmentationDataset` takes its items: a pose file, its rate and frame
count, and the sign and phrase spans in milliseconds. `ProjectDataset` adds:

  * `levels`, the levels the corpus annotates, by upstream's names (`sign`,
    `sentence`). At any other level an item's labels are `UNK`, not `O`:
    upstream masks `UNK` out of the loss, and our metrics skip it, so a level
    without gold gives no signal rather than the signal "never a segment".
  * `evaluation_only`: nothing is trained on the corpus, and it cannot be the
    first validation set, which selects the checkpoint (`train.py`).
  * the facts of the corpus that `train.py` reads, so that it decides nothing by the
    name of a dataset: `corpus()`, the folder of the corpus in the paths file, and
    `data_loader`, its loader, both recorded by a run that trains on it;
    `data_report`, whether `data_stats.py` describes the corpus; and `scorer()`, what
    scores a run on the set when training ends.
  * `__getitem__`: a training window under our frame-rate augmentation, tempo
    stretch or frame dropout comes from `fps_augment.load_item`, so that no
    trick moves a frame against its label; any other item is upstream's.

`to_ms` turns the spans of the project's loaders, in seconds, into the
milliseconds upstream takes, and `LOADER_SPLITS` upstream's split names (`train`,
`dev`, `test`) into those every loader takes (`train`, `validation`, `test`).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from sign_language_segmentation.datasets.common import BaseSegmentationDataset
from sign_language_segmentation.utils.bio import BIO

#: upstream's split names (`Split`) -> the names every loader of `datasets/` takes
LOADER_SPLITS = {"train": "train", "dev": "validation", "test": "test"}


class ProjectDataset(BaseSegmentationDataset):
    """Upstream's dataset base, with the levels the corpus annotates."""

    #: the levels the corpus annotates, by upstream's names
    levels = ("sign", "sentence")

    #: True for a corpus only evaluated on, never trained on or selected on
    evaluation_only = False

    #: the loader of the corpus, as the record of a run on it names it
    data_loader = None

    #: True when `experiments/data_stats.py` describes the corpus, so that a run that
    #: trains on it writes the data report
    data_report = False

    @classmethod
    def corpus(cls) -> str | None:
        """The folder of the corpus, from the paths file: the corpus and the poses that
        the record of a run on it names. None here; an adapter names its key, written
        as a string literal, as every key the code asks for is (tests/test_paths.py)."""
        return None

    @classmethod
    def scorer(cls) -> str | None:
        """What scores a run on this set when training ends, or None.

        `benchmark`, `benchmark/predict_2026.py` then `score.py`, for a benchmark
        dataset: one named in `datasets.BENCHMARK`, the one place that says so. An
        adapter of another set names the script that scores it.
        """
        from datasets import BENCHMARK

        return "benchmark" if cls.dataset_name in BENCHMARK else None

    @staticmethod
    def loader_split(split) -> str:
        """The loaders' name of upstream's split `split`, a `Split` or its value."""
        return LOADER_SPLITS[str(split)]

    def __getitem__(self, idx: int) -> dict:
        from experiments.fps_augment import load_item, uses_ours

        datum = (load_item(self, self.items[idx]) if uses_ours(self)
                 else super().__getitem__(idx))
        for level in datum["bio"]:
            if level not in self.levels:
                datum["bio"][level] = torch.full_like(datum["bio"][level], BIO["UNK"])
        return datum


def to_ms(spans) -> list[dict[str, float]]:
    """Spans in seconds (`start_time`, `end_time`) as upstream's spans in milliseconds."""
    return [{"start": s["start_time"] * 1000, "end": s["end_time"] * 1000} for s in spans]
