"""The summary page of experiments/: its rows, the page, and its values against the README."""

import pytest
from experiments import summary_page

from tests.project_files import ROOT


@pytest.fixture(scope="module")
def groups():
    return summary_page.scored_groups(summary_page.load())       # scores the files once


def test_every_file_of_the_page_file_is_a_prediction_file():
    page = summary_page.load()
    files = [f for group in page["groups"] for row in group["rows"] for f in row["files"]]
    missing = [f for f in files if not (summary_page.PREDICTIONS / f).is_file()]
    assert not missing, missing


def test_the_page_builds_with_each_row_once(groups):
    page = summary_page.build(summary_page.load(), groups)
    for group in groups:
        for row in group["rows"]:
            assert page.count(f"<code>{row['name']}</code>") == 1, row["name"]


def test_a_marked_row_that_is_not_on_the_page_stops_it(groups):
    page = summary_page.load()
    page["italic"]["rows"] = ["02_pretrain_youtube_rpro"]                # misspelt
    with pytest.raises(SystemExit, match="02_pretrain_youtube_rpro"):
        summary_page.build(page, groups)


def readme_rows() -> dict:
    """The DGS table of experiments/README.md: run name -> its ten values, as written."""
    text = (ROOT / "experiments" / "README.md").read_text()
    lines = text[text.index("## Ablations on the Public DGS Corpus"):].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    rows = {}
    for line in lines[start + 3:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip().replace("**", "") for cell in line.strip().strip("|").split("|")]
        if cells[2]:                                                # not a group row
            rows[cells[0].strip("`")] = cells[2:12]
    return rows


def test_values_equal_the_readme_where_the_row_is_there_too(groups):
    readme = readme_rows()
    shared = [row for group in groups for row in group["rows"] if row["name"] in readme]
    assert shared
    for row in shared:
        assert [f"{v:.3f}" for v in row["values"]] == readme[row["name"]], row["name"]
