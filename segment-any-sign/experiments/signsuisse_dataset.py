"""Register SignSuisse (DSGS) as a validation set of a training run, scored at the sign level.

`--val-datasets dgs_corpus,signsuisse` validates a run on the 100 SignSuisse
validation clips beside the DGS ones, and logs their metrics under
`validation_signsuisse_*`. Nothing is trained on SignSuisse, and it cannot be the
first validation set, which selects the checkpoint (`train.py`): the adapter is
`evaluation_only`. It gives the validation split only; its test clips are kept for
the benchmark, which reads them through `benchmark/predict_2026.py` and the loader,
not through this adapter.

The clips, their gold and their exact frame rate are those of
[`../datasets/signsuisse/load.py`](../datasets/signsuisse/load.py), the loader the
prediction scripts read. The corpus annotates the sign level only (`levels`), so
the phrase labels are `UNK` ([`dataset_adapter.py`](dataset_adapter.py)): the metrics
of the set are those of the sign level, and the phrase loss it logs,
`validation_signsuisse_sentence_loss`, is always 0.

    from experiments import signsuisse_dataset   # registers "signsuisse"
"""

from __future__ import annotations

import sys
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths
from datasets.poses import pose_meta
from datasets.signsuisse import load

from experiments.dataset_adapter import ProjectDataset, to_ms
from sign_language_segmentation.datasets.common import Split, register_dataset


class SignSuisseDataset(ProjectDataset):
    """The SignSuisse validation clips, for validation during a run."""

    dataset_name = "signsuisse"
    levels = ("sign",)
    evaluation_only = True
    data_loader = "datasets/signsuisse/load.py"

    @classmethod
    def corpus(cls) -> str | None:
        return paths.lookup("data.signsuisse.root")

    def __init__(self, split: Split = Split.DEV, num_frames: int = 1024, velocity: bool = False,
                 fps_aug: bool = False, frame_dropout: float = 0.0, body_part_dropout: float = 0.0,
                 limit: int | None = None):
        if split != Split.DEV:
            raise ValueError(f"signsuisse is for validation only: it has no {split} split here "
                             f"(nothing is trained on it, and its test clips are kept for the "
                             f"benchmark)")
        self.split = split
        self.num_frames = num_frames
        self.velocity = velocity
        self.fps_aug = fps_aug
        self.frame_dropout = frame_dropout
        self.body_part_dropout = body_part_dropout

        self.items = []
        for spec in load.clip_specs("validation"):
            if limit is not None and len(self.items) >= limit:
                break
            # the frame count from the header; the rate is the video's, exact
            self.items.append({"id": spec["id"], "pose_path": spec["pose_path"],
                               "fps": float(Fraction(spec["fps"])),
                               "total_frames": pose_meta(spec["pose_path"], {})[1],
                               "glosses": to_ms(spec["spans"]["sign"]),
                               "sentences": to_ms(spec["spans"]["phrase"])})
        limited = f", limited to {limit}" if limit is not None else ""
        print(f"SignSuisseDataset({split}): {len(self.items)} clips{limited}")

    @classmethod
    def from_args(cls, split: Split, args: Namespace, **augment_kwargs) -> SignSuisseDataset:
        return cls(split=split, limit=getattr(args, "limit", None), **augment_kwargs)


register_dataset(SignSuisseDataset.dataset_name, SignSuisseDataset)
