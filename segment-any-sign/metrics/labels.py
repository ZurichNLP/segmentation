"""Upstream's frame labels and level names, and ours.

The 2026 model, upstream's package, labels a frame `UNK 0, O 1, B 2, I 3` and names its
two levels `sign` and `sentence`. The metrics and decoders of this folder, the 2023 model
and every prediction file label a frame `O 0, B 1, I 2` and name the levels `sign` and
`phrase`. Every script that turns the one into the other reads these two tables.
"""

#: upstream's ids -> ours. UNK has no counterpart: it marks the padding of a batch and
#: the frames of a level without gold, which the readers leave out or read as O
BIO_2026_TO_OURS = {1: 0, 2: 1, 3: 2}

#: upstream's level names -> ours
LEVELS = {"sign": "sign", "sentence": "phrase"}
