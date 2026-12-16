"""Splits that every corpus loader can make the same way.

`hash_pick` takes a fixed number of ids from each group, chosen by hash, so that every
group weighs the same in what is picked, whatever its share of the corpus, and so that
what is picked never depends on the order of the files. The YouTube-SL-25 dev set
(`youtube_sl25/load.py`, `dev_ids`) and the SignSuisse validation set
(`signsuisse/load.py`, `split_ids`) are picked this way.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable


def hash_pick(ids: Iterable[str], group_of: Callable[[str], Hashable], per_group: int,
              salt: str) -> set[str]:
    """The first `per_group` ids of each group, in the order of sha256(salt + id).

    `group_of` gives the group of an id. A group with fewer ids is taken whole. What is
    picked depends only on the ids, their groups, `per_group` and `salt`.
    """
    by_group: dict[Hashable, list[str]] = defaultdict(list)
    for id_ in ids:
        by_group[group_of(id_)].append(id_)

    chosen = set()
    for members in by_group.values():
        ordered = sorted(members, key=lambda v: hashlib.sha256(f"{salt}{v}".encode()).hexdigest())
        chosen.update(ordered[:per_group])
    return chosen
