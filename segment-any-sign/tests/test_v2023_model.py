"""The weights of a 2023 model, from the tag `v2023` (`v2023_model` of the DGS loader).

`git_show` is replaced, and the folder of the weights is a temporary one: no tag is read
and nothing is written into the repository.

    cd segment-any-sign && pytest tests/test_v2023_model.py
"""

import pytest


def test_a_missing_model_is_written_from_the_tag_and_an_existing_one_is_left(tmp_path,
                                                                             monkeypatch):
    from datasets.public_dgs_corpus import load

    read = []

    def git_show(ref, path):
        read.append((ref, path))
        return b"weights of the tag"

    monkeypatch.setattr(load, "git_show", git_show)
    monkeypatch.setattr(load, "V2023_CACHE", tmp_path / "v2023")

    path = load.v2023_model("model_E4s-1.pth")
    assert path == tmp_path / "v2023" / "model_E4s-1.pth"
    assert path.read_bytes() == b"weights of the tag"
    assert read == [("v2023", "sign_language_segmentation/dist/model_E4s-1.pth")]

    path.write_bytes(b"weights already there")
    assert load.v2023_model("model_E4s-1.pth").read_bytes() == b"weights already there"
    assert len(read) == 1


def test_only_the_models_of_the_tag():
    from datasets.public_dgs_corpus import load

    assert set(load.V2023_MODELS) == {"model_E1s-1.pth", "model_E4s-1.pth", "model.pth"}
    assert [name for name, e4 in load.V2023_MODELS.items() if e4] == ["model_E4s-1.pth"]
    with pytest.raises(ValueError, match="no 2023 model"):
        load.v2023_model("model_E9.pth")
