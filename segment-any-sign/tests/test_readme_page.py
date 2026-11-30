"""The names of readme_page.yaml, which presents experiments/README.md as a page."""

import yaml

from tests.test_locations import needs

pytestmark = needs("markdown_it", "mdit_py_plugins")


def test_every_name_of_the_page_file_is_in_the_readme():
    from experiments import readme_page
    page = yaml.safe_load(readme_page.PAGE.read_text())
    tables = {table.heading: table for table in readme_page.tables(readme_page.README.read_text())}
    names = {name for table in tables.values() for name in table.names}
    for metric in page["metrics"]["higher"] + page["metrics"]["near_one"]:
        assert any(name.rsplit(" ", 1)[-1] == metric for name in names), metric
    for heading, spec in page["tables"].items():
        table = tables[heading]
        runs = {row.cells[0].text for row in table.rows if not row.group}
        named = [spec.get("key_rows", [])] + [spec[key]["rows"] for key in ("not_comparable", "italic") if key in spec]
        assert {run for rows in named for run in rows} <= runs, heading
        for key in ("not_comparable", "italic"):
            if key in spec:
                assert set(spec[key]["columns"]) <= set(table.names), (heading, key)
