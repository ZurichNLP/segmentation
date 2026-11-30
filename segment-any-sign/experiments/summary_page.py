"""Write the summary table of the DGS validation rows as one page.

    python experiments/summary_page.py

writes experiments/summary.html, not committed: one table, its style and its script
inside. The rows are those of summary_page.yaml, in its groups and its order. Every
number is scored by benchmark/score.py from the prediction files the YAML names:
`score_file` for a row of one file, `mean_row` for a row of the files of a run's
seeds, the mean of their unrounded values. No number comes from the README or is
written by hand.

The table has two header rows, Sign and Phrase over their metrics, with the direction
of each metric after its name; a row for each group across the table; numbers
right-aligned in tabular figures; the run column in view when the table scrolls; and
a change column that never wraps when it fits in `WRAP` characters, and is never
narrower than that when it does not. Cells that the YAML marks as not comparable get
an asterisk and the footnote under the table, cells it marks as italic get italics,
and neither is ever highlighted.

The best value of each column within each group, `%` nearest 1, is computed here from
the values as shown and set in bold; a group of one row has none. The button of the
page switches to the highest value of each column over the whole table, which the
browser compares from the values shown.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.score import COLUMNS, HEADERS, LEVELS, SEED, mean_row, score_file

HERE = Path(__file__).resolve().parent
PAGE = HERE / "summary_page.yaml"
TEMPLATE = HERE / "summary_page.html"
OUT = HERE / "summary.html"
PREDICTIONS = HERE / "predictions"

WRAP = 32                       # characters
NEAR_ONE = "percentage"         # the one metric that is best near 1


def load() -> dict:
    """The groups, rows and marked cells of the page, from summary_page.yaml."""
    return yaml.safe_load(PAGE.read_text())


def columns() -> list[tuple[str, str, str]]:
    """Each column of numbers: its level, its metric and its name, such as "Sign F1-ma"."""
    return [(level, metric, f"{level.capitalize()} {HEADERS[metric]}")
            for level in LEVELS for metric in COLUMNS]


def scored_groups(page: dict) -> list[dict]:
    """The groups of the page, each row with its name, its change and its ten values.

    A row of several files is the mean row of `score.py`, which stops unless they are
    seeds of one run; its change then ends with the number of seeds and the seeds.
    """
    groups = []
    for group in page["groups"]:
        rows = []
        for row in group["rows"]:
            files = [score_file(PREDICTIONS / name) for name in row["files"]]
            scored, change = files[0], row["change"]
            if len(files) > 1:
                scored = mean_row(files)
                seeds = ", ".join(SEED.search(f["model"]).group(1) for f in files)
                change += f", mean of {len(files)} seeds: {seeds}"
            rows.append({"name": row["name"], "change": change,
                         "values": [scored["levels"][level][metric] for level, metric, _ in columns()]})
        groups.append({"label": group["label"], "rows": rows})
    return groups


def best(rows: list[dict], unranked: set) -> set[tuple[int, int]]:
    """The cells in bold in one group: the best value of each column, as shown.

    `unranked` holds the (row name, column) of the marked cells, which are left out.
    """
    if len(rows) < 2:
        return set()
    bold = set()
    for k, (_, metric, _) in enumerate(columns()):
        shown = [(i, float(f"{row['values'][k]:.3f}")) for i, row in enumerate(rows)
                 if (row["name"], k) not in unranked]
        rank = [-abs(v - 1) if metric == NEAR_ONE else v for _, v in shown]
        bold |= {(i, k) for (i, _), r in zip(shown, rank) if r == max(rank)}
    return bold


def build(page: dict, groups: list[dict]) -> str:
    """The page: the table and its footnote, in the template."""
    cols = columns()
    names = [name for _, _, name in cols]
    marks = {(row, names.index(column)): (key, page[key]["why"])
             for key in ("italic", "not_comparable")
             for row in page[key]["rows"] for column in page[key]["columns"]}
    starts = {k for k, (_, metric, _) in enumerate(cols) if metric == COLUMNS[0]}
    longest = max(len(row["change"]) for group in groups for row in group["rows"])
    change = "nw" if longest <= WRAP else "wrap"

    def header(k, metric):
        hint, arrow = ("best near 1", " →1") if metric == NEAR_ONE else ("higher is better", " ↑")
        gs = " gs" if k in starts else ""
        return (f'<th class="num{gs}" title="{hint}">{HEADERS[metric]}'
                f'<span class="dir" aria-label="{hint}">{arrow}</span></th>')

    def cell(row, k, bold):
        key, why = marks.get((row["name"], k), ("", ""))
        content = f"{row['values'][k]:.3f}"
        if bold:
            content = f"<strong>{content}</strong>"
        if key:
            content = f"<em>{content}</em>" + ("<sup>*</sup>" if key == "not_comparable" else "")
        classes = "num" + (" gs" if k in starts else "") + (" unranked" if key else "")
        title = f' title="{html.escape(why)}"' if why else ""
        return f'<td class="{classes}"{title}>{content}</td>'

    out = ["<colgroup><col><col>"
           + "".join(f'<col data-dir="{"one" if metric == NEAR_ONE else "high"}">' for _, metric, _ in cols)
           + "</colgroup>",
           f'<thead><tr><th rowspan="2" class="frozen">Run</th><th rowspan="2" class="{change}">Change</th>'
           + "".join(f'<th colspan="{len(COLUMNS)}" class="grp gs">{level.capitalize()}</th>' for level in LEVELS)
           + "</tr><tr>" + "".join(header(k, metric) for k, (_, metric, _) in enumerate(cols))
           + "</tr></thead><tbody>"]
    for group in groups:
        out.append(f'<tr class="group"><td colspan="{2 + len(cols)}">{html.escape(group["label"])}</td></tr>')
        bold = best(group["rows"], set(marks))
        for i, row in enumerate(group["rows"]):
            out.append(f'<tr><td class="nw frozen"><code>{html.escape(row["name"])}</code></td>'
                       f'<td class="{change}">{html.escape(row["change"])}</td>'
                       + "".join(cell(row, k, (i, k) in bold) for k in range(len(cols))) + "</tr>")
    out.append("</tbody>")
    table = (f'<div class="scroll"><table style="--wrap:{WRAP}ch">' + "".join(out) + "</table></div>"
             f'<p class="fn"><sup>*</sup> {html.escape(page["not_comparable"]["footnote"])}</p>')
    return TEMPLATE.read_text().replace("{{table}}", table)


def main() -> None:
    page = load()
    OUT.write_text(build(page, scored_groups(page)))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
