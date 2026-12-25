"""Register YouTube-SL-25 as a training dataset, phrase level only.

Subtitle cues supervise the phrase head; the sign head has no signal here. That
distinction has to be made in the *labels*, not just skipped downstream: giving
the sign head all-`O` would teach it that nothing is ever a sign, which is worse
than no pretraining at all. Instead the corpus annotates the phrase level only
(`levels`), so every sign frame is `UNK`, which upstream's mask removes from the
loss entirely (`ProjectDataset`, [`dataset_adapter.py`](dataset_adapter.py)).

    from experiments import youtube_dataset   # registers "youtube_25"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import paths

from sign_language_segmentation.datasets.common import (  # noqa: E402
    Split, register_dataset)

from datasets.youtube_sl25 import load as yt  # noqa: E402
from experiments.dataset_adapter import ProjectDataset


class YouTube25Dataset(ProjectDataset):
    """~38,850 videos of weak, subtitle-timed phrase boundaries."""

    dataset_name = "youtube_25"
    levels = ("sentence",)
    data_loader = "datasets/youtube_sl25/load.py"

    @classmethod
    def corpus(cls) -> str | None:
        return paths.lookup("data.youtube_sl25.root")

    @classmethod
    def scorer(cls) -> str:
        """`eval_youtube.py`: YouTube-SL-25 is no benchmark dataset, and has its own scores."""
        return "eval_youtube"

    def __init__(self, split: Split = Split.TRAIN, per_language: int = yt.DEV_PER_LANGUAGE,
                 dev_filter: bool = False, **settings):
        """`settings` are those of `ProjectDataset`. No sign spans: the sign labels are
        UNK, see `levels`."""
        super().__init__(split, per_language=per_language, dev_filter=dev_filter, **settings)
        hours = sum(i["total_frames"] / i["fps"] for i in self.items) / 3600
        cues = sum(len(i["sentences"]) for i in self.items)
        limited = f", limited to {self.limit}" if self.limit is not None else ""
        print(f"YouTube25Dataset({split}): {len(self.items):,} videos, "
              f"{hours:,.0f} h, {cues:,} cues{limited}")

    @classmethod
    def clip_specs(cls, split: str, per_language: int, dev_filter: bool):
        return yt.clip_specs(split, per_language=per_language, dev_filter=dev_filter)

    def __getitem__(self, index: int) -> dict:
        try:
            return super().__getitem__(index)
        except Exception as error:
            # a truncated pose should cost one sample, not the whole run
            print(f"skipping {self.items[index]['id']}: {type(error).__name__}: {error}")
            return self[(index + 1) % len(self)]

    def get_split_manifest(self) -> dict:
        return {"dataset": self.dataset_name,
                "source": self.corpus(),
                "level": "phrase only (sign head masked)",
                "dev_filter": self.dev_filter,
                "splits": {s.value: sorted(ids)
                           for s, ids in self._all_split_ids.items()}}

    @classmethod
    def options_from(cls, args) -> dict:
        return {"per_language": getattr(args, "dev_per_language", yt.DEV_PER_LANGUAGE),
                "dev_filter": getattr(args, "dev_filter", "off") == "on"}


register_dataset(YouTube25Dataset.dataset_name, YouTube25Dataset)
