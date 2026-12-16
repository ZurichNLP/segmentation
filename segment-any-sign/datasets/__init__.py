"""The corpora, one folder each, and the names of those the benchmark predicts.

`BENCHMARK` maps the name of a benchmark dataset to the folder under `datasets/` whose
`load.py` gives its clips (`benchmark_clips`). The name is what the prediction scripts
take as `--dataset`; the folder is what a prediction file names under `dataset`. This
module imports nothing, so that every environment can read it.
"""

BENCHMARK = {"dgs_corpus": "public_dgs_corpus", "signsuisse": "signsuisse"}
