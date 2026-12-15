"""Ids picked by hash, a fixed number from each group: `datasets.splits.hash_pick`, and the
YouTube-SL-25 dev set, which is picked with it (`dev_ids`).

Run from `segment-any-sign/`:
    pytest tests/test_splits.py

The ids are made up. Under the salt "s_", sha256(salt + id) orders group a as a4, a1, a2,
a3 and group b as b1, b2; under "t_", group a as a2, a3, a1, a4.
"""

IDS = ["a1", "a2", "a3", "a4", "b1", "b2"]


def group(id_: str) -> str:
    return id_[0]


def test_the_first_ids_of_each_group_in_sha256_order():
    from datasets.splits import hash_pick

    assert hash_pick(IDS, group, 1, "s_") == {"a4", "b1"}
    assert hash_pick(IDS, group, 2, "s_") == {"a4", "a1", "b1", "b2"}


def test_another_salt_gives_another_order():
    from datasets.splits import hash_pick

    assert hash_pick(IDS, group, 2, "t_") == {"a2", "a3", "b1", "b2"}


def test_a_group_smaller_than_the_count_is_taken_whole():
    from datasets.splits import hash_pick

    assert hash_pick(IDS, group, 3, "s_") == {"a4", "a1", "a2", "b1", "b2"}


def test_the_order_of_the_ids_does_not_matter():
    from datasets.splits import hash_pick

    for ids in (IDS[::-1], ["b2", "a3", "b1", "a1", "a4", "a2"], iter(IDS), dict.fromkeys(IDS)):
        assert hash_pick(ids, group, 2, "s_") == {"a4", "a1", "b1", "b2"}


def test_youtube_dev_ids_take_each_language_in_sha256_order(monkeypatch):
    from datasets.youtube_sl25 import load as yt

    # nine made-up videos; vid_i is not in the metadata, so it joins vid_f in "???"
    index = dict.fromkeys(f"vid_{c}" for c in "abcdefghi")
    languages = {"vid_a": "ase", "vid_b": "ase", "vid_c": "ase", "vid_d": "gsg", "vid_e": "gsg",
                 "vid_f": "???", "vid_g": "bfi", "vid_h": "bfi"}
    monkeypatch.setattr(yt, "languages", lambda: languages)
    # the ids of each language are taken in the order of sha256("ytsl25_" + id);
    # vid_i joins vid_f in "???"
    assert yt.dev_ids(index, 1) == {"vid_c", "vid_e", "vid_g", "vid_i"}
    assert yt.dev_ids(index, 2) == {"vid_b", "vid_c", "vid_d", "vid_e", "vid_f", "vid_g",
                                    "vid_h", "vid_i"}
