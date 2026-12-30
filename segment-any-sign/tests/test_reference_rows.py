"""The reference rows of the figures: committed prediction files that exist.

`plot_segmentation.REFERENCES` names, for each validation set, the committed validation
predictions drawn beside ours. A file that is not there drops its row without an error,
so a misspelt name would go unseen: every name must be a file of the repository.

    cd segment-any-sign && pytest tests/test_reference_rows.py
"""

from tests.project_files import ROOT, project_files


def test_every_reference_of_the_figures_is_a_committed_validation_file():
    import json

    from experiments.plot_segmentation import REFERENCES

    named = [path for rows in REFERENCES.values() for path in rows.values()]
    assert named
    for path in named:
        assert path in project_files(".json"), path
        assert json.loads((ROOT / path).read_text())["split"] == "validation", path
