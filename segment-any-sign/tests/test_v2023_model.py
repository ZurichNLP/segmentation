"""The files of the tag `v2023` (`datasets/v2023_tag.py`): the weights of a 2023 model
(`v2023_model`), and any file through `v2023_file`.

`git_show` is replaced, and the folder of the files is a temporary one: no tag is read
and nothing is written into the repository.

    cd segment-any-sign && pytest tests/test_v2023_model.py
"""

import pytest


def test_a_missing_model_is_written_from_the_tag_and_an_existing_one_is_left(tmp_path,
                                                                             monkeypatch):
    from datasets import v2023_tag

    read = []

    def git_show(ref, path):
        read.append((ref, path))
        return b"weights of the tag"

    monkeypatch.setattr(v2023_tag, "git_show", git_show)
    monkeypatch.setattr(v2023_tag, "V2023_CACHE", tmp_path / "v2023")

    path = v2023_tag.v2023_model("model_E4s-1.pth")
    assert path == tmp_path / "v2023" / "model_E4s-1.pth"
    assert path.read_bytes() == b"weights of the tag"
    assert read == [("v2023", "sign_language_segmentation/dist/model_E4s-1.pth")]

    path.write_bytes(b"weights already there")
    assert v2023_tag.v2023_model("model_E4s-1.pth").read_bytes() == b"weights already there"
    assert len(read) == 1


def test_only_the_models_of_the_tag():
    from datasets import v2023_tag

    assert set(v2023_tag.V2023_MODELS) == {"model_E1s-1.pth", "model_E4s-1.pth", "model.pth"}
    assert [name for name, e4 in v2023_tag.V2023_MODELS.items() if e4] == ["model_E4s-1.pth"]
    with pytest.raises(ValueError, match="no 2023 model"):
        v2023_tag.v2023_model("model_E9.pth")


def test_a_write_stopped_before_its_rename_leaves_no_file_under_the_name(tmp_path,
                                                                         monkeypatch):
    """A kill during the write: under the name is the whole file or nothing."""
    from datasets import v2023_tag

    blob = "sign_language_segmentation/src/utils/probs_to_segments.py"
    monkeypatch.setattr(v2023_tag, "git_show", lambda ref, path: b"the decoder of the tag")
    monkeypatch.setattr(v2023_tag, "V2023_CACHE", tmp_path / "v2023")

    class Killed(Exception):
        pass

    def killed(source, target):
        raise Killed

    with monkeypatch.context() as stopped:
        stopped.setattr(v2023_tag.os, "replace", killed)
        with pytest.raises(Killed):
            v2023_tag.v2023_file(blob)
    assert not (tmp_path / "v2023" / "probs_to_segments.py").exists()

    path = v2023_tag.v2023_file(blob)
    assert path == tmp_path / "v2023" / "probs_to_segments.py"
    assert path.read_bytes() == b"the decoder of the tag"
