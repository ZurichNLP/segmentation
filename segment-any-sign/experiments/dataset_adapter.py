"""What every dataset adapter of ours shares, on top of upstream's base.

An adapter registers a corpus with upstream's `register_dataset`, so that
`train.py` can train or validate on it ([`dgs_dataset.py`](dgs_dataset.py),
[`youtube_dataset.py`](youtube_dataset.py),
[`signsuisse_dataset.py`](signsuisse_dataset.py)). Upstream's
`BaseSegmentationDataset` takes its items: a pose file, its rate and frame
count, and the sign and phrase spans in milliseconds. `ProjectDataset` adds:

  * one constructor and one `from_args` for every adapter: they store the settings
    of the run, and fill `items` from the clip specs of the corpus (`clip_specs`,
    the one shape every loader gives, `../datasets/README.md`), one item for each
    clip. An adapter writes only what is its own: its name and facts, its loader
    call (`clip_specs`, a class method, so that the figures can read the clips of a
    set without building it) and the options of that call (`options_from`), and
    the line it prints.

  * `levels`, the levels the corpus annotates, by upstream's names (`sign`,
    `sentence`). At any other level an item's labels are `UNK`, not `O`:
    upstream masks `UNK` out of the loss, and our metrics skip it, so a level
    without gold gives no signal rather than the signal "never a segment".
  * `evaluation_only`: nothing is trained on the corpus, and it cannot be the
    first validation set, which selects the checkpoint (`train.py`).
  * the facts of the corpus that `train.py` reads, rather than the name of a dataset:
    `corpus()`, the folder of the corpus in the paths file, and
    `data_loader`, its loader, both recorded by a run that trains on it;
    `data_report`, whether `data_stats.py` describes the corpus; `scorer()`, what
    scores a run on the set when training ends; and `figures`, whether a run draws
    figures of the set (`plot_segmentation.py`). `train.py` still tests the name of a
    dataset in three places: `youtube_25`, for the line on the YouTube dev filter it
    prints (`report_effective_config`), and `dgs_corpus`, for the `--phrase` of
    `predict_2026.py` and for the DGS file of `add_result_row.py` at the end of a run
    (`evaluate_best_checkpoint`).
  * `__getitem__`: a training window under our frame-rate augmentation, tempo
    stretch or frame dropout comes from `fps_augment.load_item`, so that no
    trick moves a frame against its label; any other item is upstream's.

`to_ms` turns the spans of the project's loaders, in seconds, into the
milliseconds upstream takes, and `LOADER_SPLITS` upstream's split names (`train`,
`dev`, `test`) into those every loader takes (`train`, `validation`, `test`).
`registry` gives upstream's registry with every adapter in it, for `train.py` and the
figures, and `figure_sets` the sets among some names whose figures a run draws.
"""

from __future__ import annotations

import importlib
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets.poses import pose_meta

from sign_language_segmentation.datasets.common import DATASET_REGISTRY, BaseSegmentationDataset, Split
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

    #: True when a run draws figures of the validation clips of the set
    #: (`plot_segmentation.py`, through `clip_specs`)
    figures = True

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

    def __init__(self, split: Split = Split.TRAIN, num_frames: int = 1024,
                 velocity: bool = False, fps_aug: bool = False, frame_dropout: float = 0.0,
                 body_part_dropout: float = 0.0, fps_resample: bool = False,
                 tempo_stretch: bool = False, limit: int | None = None, **options):
        """Store the settings, and fill `items` from the clip specs of the split.

        `options` are the adapter's own, those of its loader call (`clip_specs`); each
        is kept as an attribute of the same name.

        `fps_resample` and `tempo_stretch` are our frame-rate augmentation and tempo
        stretch (`fps_augment.py`), both training only; upstream's `fps_aug` stays off
        in a run. `limit` keeps the first N clips of the split that have a span:
        enough to exercise the whole path in seconds, deterministic, so a limited run
        is reproducible; never for a reported number.

        An item is a clip spec in upstream's terms: the rate as a float (a loader may
        give an int or `"p/q"`), the frame count from the spec or, where the loader
        does not read it, from the pose header, and the spans in milliseconds.
        """
        self.split = split
        self.num_frames = num_frames
        self.velocity = velocity
        self.fps_aug = fps_aug
        self.frame_dropout = frame_dropout
        self.body_part_dropout = body_part_dropout
        self.fps_resample = fps_resample
        self.tempo_stretch = tempo_stretch
        self.limit = limit
        for name, value in options.items():
            setattr(self, name, value)

        self._init_split_tracking()
        self.items = []
        for spec in self.clip_specs(self.loader_split(split), **options):
            if limit is not None and len(self.items) >= limit:
                break
            spans = spec["spans"]
            if limit is not None and not (spans["sign"] or spans["phrase"]):
                continue
            total_frames = (spec["total_frames"] if "total_frames" in spec
                            else pose_meta(spec["pose_path"], {})[1])
            self._track_and_filter(spec["id"], split, {
                "id": spec["id"], "pose_path": spec["pose_path"],
                "fps": float(Fraction(spec["fps"])), "total_frames": total_frames,
                "glosses": to_ms(spans["sign"]), "sentences": to_ms(spans["phrase"])})

    @classmethod
    def clip_specs(cls, split: str, **options):
        """The clip specs of the corpus for `split`, by the loaders' name: the call of
        the adapter's loader, with its own options."""
        raise NotImplementedError(f"{cls.__name__} names no loader call")

    @classmethod
    def from_args(cls, split: Split, args, **augment_kwargs):
        """The adapter for upstream's `build_datasets`: our settings from the options of
        the run, the adapter's own options (`options_from`), and the augmentation upstream
        passes."""
        return cls(split=split, limit=getattr(args, "limit", None),
                   fps_resample=getattr(args, "fps_resample", False),
                   tempo_stretch=getattr(args, "tempo_stretch", False),
                   **cls.options_from(args), **augment_kwargs)

    @classmethod
    def options_from(cls, args) -> dict:
        """The adapter's own options, from the options of a run: none here."""
        return {}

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


def registry() -> dict:
    """Upstream's dataset registry, with our adapters in it.

    Every module `experiments/*_dataset.py` is an adapter, and importing it registers
    its dataset (`register_dataset`): an adapter is added by writing its module, and no
    list names them.
    """
    for module in sorted(Path(__file__).parent.glob("*_dataset.py")):
        importlib.import_module(f"experiments.{module.stem}")
    return DATASET_REGISTRY


def figure_sets(names) -> list[str]:
    """The validation sets among `names` whose figures a run draws.

    Those whose adapter says so (`figures`); `plot_segmentation.py` refuses any other name.
    """
    registered = registry()
    return [name for name in names if getattr(registered.get(name), "figures", False)]
