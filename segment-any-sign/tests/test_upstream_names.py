"""The names of upstream's package that `train.py` replaces while a run trains.

`patch_upstream` of `experiments/train.py` replaces six names: `PoseTaggingModel` of
upstream's training and of its loader, `get_dataloader` and `pl` of its training, and
`create_bio` and `open` of `datasets/common.py`. A replacement works only while the
module holds the name and the function of upstream that must read it names it: were
either renamed upstream, the assignment would add a name nobody reads, and nothing
would fail. `open` is the builtin, which a global of the module of that name shadows.

    cd segment-any-sign && pytest tests/test_upstream_names.py
"""

import pytest

from tests.test_locations import UPSTREAM, needs

#: (module of upstream, name train.py replaces in it, function of the module that reads it)
REPLACED = [
    ("sign_language_segmentation.train", "PoseTaggingModel", "train"),
    ("sign_language_segmentation.train", "get_dataloader", "train"),
    ("sign_language_segmentation.train", "pl", "train"),
    ("sign_language_segmentation.bin", "PoseTaggingModel", "_load_model_uncached"),
    ("sign_language_segmentation.bin", "PoseTaggingModel", "_load_from_safetensors"),
    ("sign_language_segmentation.datasets.common", "create_bio", "load_and_augment"),
    ("sign_language_segmentation.datasets.common", "open", "load_and_augment"),
]


@needs(*UPSTREAM)
@pytest.mark.parametrize("module, name, function", REPLACED,
                         ids=[f"{m.rsplit('.', 1)[-1]}.{f}:{n}" for m, n, f in REPLACED])
def test_upstream_holds_and_reads_each_name_train_py_replaces(module, name, function, monkeypatch):
    import builtins
    import importlib
    import sys

    # upstream's args.py parses the command line when its training module is imported
    monkeypatch.setattr(sys, "argv", ["train.py"])
    owner = importlib.import_module(module)
    assert name in vars(owner) or (name == "open" and hasattr(builtins, name))
    assert name in getattr(owner, function).__code__.co_names
