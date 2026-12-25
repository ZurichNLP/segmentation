"""Register our shared DGS clips as a dataset the 2026 training code can use.

The 2026 `DGSSegmentationDataset` expects `<corpus>/videos/<doc>/data.eaf` plus
poses keyed by video MD5. We have neither that tree nor the DGS videos the MD5s
come from — what we have is the download archive, keyed `<doc>_<person>.pose`.

Rather than rebuild the tree, this registers an adapter over
[`../datasets/public_dgs_corpus/load.py`](../datasets/public_dgs_corpus/load.py)
under the name **`dgs_corpus`**, so `--datasets dgs_corpus` trains on exactly the
clips, filters and gold the benchmark scores. That is the point: a training run
and a benchmark row must not be able to disagree about what the data is.

Everything downstream — windowing, augmentation, BIO construction, collation — is
upstream's `load_and_augment`, untouched, except for training windows under
`--fps-aug on`, `--tempo-stretch on` or frame dropout, which come from our
`fps_augment.load_item` so that no trick can move a frame against its label
(`ProjectDataset`, [`dataset_adapter.py`](dataset_adapter.py)). The corpus
annotates both levels.

    from experiments import dgs_dataset  # registers "dgs_corpus"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sign_language_segmentation.datasets.common import (  # noqa: E402
    Split, register_dataset)

import paths
from datasets.public_dgs_corpus import load as dgs_data  # noqa: E402
from experiments.dataset_adapter import ProjectDataset


class DGSCorpusDataset(ProjectDataset):
    """Public DGS Corpus, read through the benchmark's own loader."""

    dataset_name = "dgs_corpus"
    data_loader = "datasets/public_dgs_corpus/load.py (archive, native fps)"
    data_report = True

    @classmethod
    def corpus(cls) -> str | None:
        return paths.lookup("data.public_dgs_corpus.downloads")

    def __init__(self, split: Split = Split.TRAIN, phrase: str = "glosses",
                 backup: str | None = None,   # None: the folder of the paths file
                 splits_path: str | None = None, **settings):
        """`settings` are those of `ProjectDataset`. Velocity is off by default, as in
        train.py: a velocity-on model takes 50x6 and a velocity-off one 50x3, so a
        mismatch is fatal rather than silent."""
        super().__init__(split, phrase=phrase, backup=backup, splits_path=splits_path,
                         **settings)
        limited = f", limited to {self.limit}" if self.limit is not None else ""
        print(f"DGSCorpusDataset({split}): {len(self.items)} videos, "
              f"phrase={phrase}{limited}")

    @classmethod
    def clip_specs(cls, split: str, phrase: str, backup: str | None, splits_path: str | None):
        # reads only .pose headers, so building the item list stays cheap even
        # though the bodies are 50fps
        return dgs_data.clip_specs(split, phrase, backup, splits_path)

    def get_split_manifest(self) -> dict:
        return {
            "dataset": self.dataset_name,
            "source": self.data_loader,
            "phrase": self.phrase,
            "splits": {s.value: sorted(ids) for s, ids in self._all_split_ids.items()},
        }

    @classmethod
    def options_from(cls, args) -> dict:
        return {"phrase": getattr(args, "phrase", "glosses"),
                "backup": getattr(args, "backup", None),
                "splits_path": getattr(args, "splits_path", None)}


register_dataset(DGSCorpusDataset.dataset_name, DGSCorpusDataset)
