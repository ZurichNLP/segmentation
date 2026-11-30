"""Write README.md of this folder as one page, with its tables laid out for reading.

    python experiments/readme_page.py

writes README.html beside README.md: one file, its style and its script inside, that
a browser opens from the checkout. The page is not committed.

The page is the README as markdown-it renders it, each table laid out from its own
markdown:

* a header row that starts with an empty cell, over a first row all in bold, gives
  two header rows: each label of the first spans the columns up to the next label,
  and the columns before the first label span both rows. A header row of empty cells
  is left out;
* a row whose first cell is in italics, with the other cells empty, is a group row
  across the table;
* a column of numbers, dashes and empty cells is right-aligned, in tabular figures;
* a column of text whose longest cell fits in `WRAP` characters never wraps, and a
  longer one is never narrower than that;
* a table with two header rows may run wider than the text, and keeps its first
  column in view when it scrolls.

`readme_page.yaml` holds what the README cannot say: the direction of each metric,
and for a table its key rows, the cells that are not comparable with their column
and the cells in italics; both kinds are left out of the best of the whole table.
`readme_page.html` holds the style and the script.

Nothing here computes a value: the best of each group is the bold of the README. The
button that marks the best of the whole table compares, in the browser, the values
the page shows.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from markdown_it import MarkdownIt
from mdit_py_plugins.anchors import anchors_plugin

HERE = Path(__file__).resolve().parent
README = HERE / "README.md"
PAGE = HERE / "readme_page.yaml"
TEMPLATE = HERE / "readme_page.html"
OUT = HERE / "README.html"

WRAP = 32                                   # characters
NUMBER = re.compile(r"—|\d[\d,]*(\.\d+)?")

MD = MarkdownIt("commonmark", {"html": False}).enable("table").use(anchors_plugin, max_level=3)


@dataclass
class Cell:
    html: str       # as markdown-it renders it
    text: str       # without markup: what readme_page.yaml names a row by
    bold: bool      # the whole cell
    italic: bool    # the whole cell


@dataclass
class Row:
    cells: list[Cell]
    group: bool     # a group row, named by its first cell


@dataclass
class Table:
    heading: str                    # the heading the table is under: its name in readme_page.yaml
    head: list[str]                 # the header of each column, as HTML; all empty: no header
    lead: int                       # with two header rows, the columns before the first label
    groups: list[tuple[str, int]]   # with two header rows, each label and the columns it spans
    names: list[str]                # each column with its label: its name in readme_page.yaml
    rows: list[Row]


def cell(inline) -> Cell:
    """A cell of a table, from the inline token markdown-it gives for it."""
    children = [c for c in inline.children or [] if c.type != "text" or c.content]   # markdown-it puts empty texts around markup
    ends = (children[0].type, children[-1].type) if children else ("", "")
    return Cell(html=MD.renderer.renderInline(children, MD.options, {}),
                text="".join(c.content for c in children if c.type in ("text", "code_inline")),
                bold=ends == ("strong_open", "strong_close"),
                italic=ends == ("em_open", "em_close"))


def read_table(heading: str, tokens) -> Table:
    """A table, from its tokens: the rules of the module's docstring."""
    lines = []
    for token in tokens:
        if token.type == "tr_open":
            lines.append([])
        elif token.type == "inline":
            lines[-1].append(cell(token))
    header, body = lines[0], lines[1:]
    rows = [Row(cells, cells[0].italic and not any(c.text for c in cells[1:])) for cells in body]
    if header[0].text or not all(c.bold for c in body[0]):
        head = [c.html for c in header] if any(c.text for c in header) else [""] * len(header)
        return Table(heading, head, 0, [], [c.text for c in header], rows)
    second = rows.pop(0).cells
    lead = next(k for k, c in enumerate(header) if c.text)
    groups, labels = [], []
    for c in header[lead:]:
        if c.text:
            groups.append((c.text, 0))
        groups[-1] = (groups[-1][0], groups[-1][1] + 1)
        labels.append(groups[-1][0])
    names = [c.text for c in second[:lead]] + [f"{label} {c.text}" for label, c in zip(labels, second[lead:])]
    return Table(heading, [html.escape(c.text) for c in second], lead, groups, names, rows)


def blocks(tokens) -> list:
    """The README in its order: the HTML between tables, and each table."""
    out, start, heading = [], 0, ""
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            heading = tokens[i + 1].content
        elif token.type == "table_open":
            out.append(MD.renderer.render(tokens[start:i], MD.options, {}))
            start = next(j for j in range(i, len(tokens)) if tokens[j].type == "table_close") + 1
            out.append(read_table(heading, tokens[i:start]))
    out.append(MD.renderer.render(tokens[start:], MD.options, {}))
    return out


def tables(text: str) -> list[Table]:
    """The tables of a README."""
    return [block for block in blocks(MD.parse(text)) if isinstance(block, Table)]


def render_table(table: Table, spec: dict, metrics: dict) -> str:
    """The HTML of one table, and its footnote under it."""
    body = [row for row in table.rows if not row.group]
    columns = range(len(table.names))
    numeric = [all(not row.cells[k].text or NUMBER.fullmatch(row.cells[k].text) for row in body)
               for k in columns]
    sense = {**dict.fromkeys(metrics["higher"], ("high", "higher is better", " ↑")),
             **dict.fromkeys(metrics["near_one"], ("one", "best near 1", " →1"))}
    direction = [numeric[k] and sense.get(table.names[k].rsplit(" ", 1)[-1]) for k in columns]
    starts = {table.lead + sum(span for _, span in table.groups[:g]) for g in range(len(table.groups))}
    frozen = spec.get("frozen_columns", 1) if table.groups else 0
    width = ["" if numeric[k] else "nw" if max(len(row.cells[k].text) for row in body) <= WRAP else "wrap"
             for k in columns]
    kinds = [[c for c in ("num" if numeric[k] else "", "gs" if k in starts else "", width[k],
                          "frozen" if k < frozen else "", "frozen-more" if 0 < k < frozen else "") if c]
             for k in columns]

    def attrs(k, *more, title=""):
        names = kinds[k] + [m for m in more if m]
        return ((f' class="{" ".join(names)}"' if names else "")
                + (f' title="{html.escape(title)}"' if title else ""))

    def header(k):
        _, hint, arrow = direction[k] or ("", "", "")
        mark = f'<span class="dir" aria-label="{hint}">{arrow}</span>' if arrow else ""
        return f"<th{attrs(k, title=hint)}>{table.head[k]}{mark}</th>"

    marks = {}
    for key in ("italic", "not_comparable"):
        if key in spec:
            for name in spec[key]["rows"]:
                for column in spec[key]["columns"]:
                    marks[name, table.names.index(column)] = (key, spec[key]["why"])

    out = ["<colgroup>" + "".join(f'<col data-dir="{direction[k][0]}">' if direction[k] else "<col>"
                                  for k in columns) + "</colgroup>"]
    if table.groups:
        out.append("<thead><tr>"
                   + "".join(f'<th rowspan="2"{attrs(k)}>{table.head[k]}</th>' for k in range(table.lead))
                   + "".join(f'<th colspan="{span}" class="grp gs">{html.escape(label)}</th>'
                             for label, span in table.groups)
                   + "</tr><tr>" + "".join(header(k) for k in columns[table.lead:]) + "</tr></thead>")
    elif any(table.head):
        out.append("<thead><tr>" + "".join(header(k) for k in columns) + "</tr></thead>")
    out.append("<tbody>")
    keys = set(spec.get("key_rows", []))
    for row in table.rows:
        if row.group:
            name = re.sub(r"^<em>(?:—\s*)?|(?:\s*—)?</em>$", "", row.cells[0].html)
            out.append(f'<tr class="group"><td colspan="{len(table.names)}">{name}</td></tr>')
            continue
        name = row.cells[0].text
        cells = []
        for k, c in enumerate(row.cells):
            key, why = marks.get((name, k), ("", ""))
            content = f"<em>{c.html}</em>" + ("<sup>*</sup>" if key == "not_comparable" else "") if key else c.html
            cells.append(f"<td{attrs(k, 'unranked' if key else '', title=why)}>{content}</td>")
        out.append(f"<tr{' data-key' if name in keys else ''}>" + "".join(cells) + "</tr>")
    out.append("</tbody>")
    kind = ["wide" if table.groups else "numtab" if any(numeric) else "text",
            "" if any(table.head) else "kv", "switches" if keys else ""]
    footnote = spec.get("not_comparable", {}).get("footnote")
    return (f'<div class="scroll{" bleed" if table.groups else ""}">'
            f'<table class="{" ".join(k for k in kind if k)}" style="--wrap:{WRAP}ch">'
            + "".join(out) + "</table></div>"
            + (f'<p class="fn"><sup>*</sup> {html.escape(footnote)}</p>' if footnote else ""))


def build() -> str:
    """The page, as one HTML file."""
    page = yaml.safe_load(PAGE.read_text())
    tokens = MD.parse(README.read_text())
    title = next(tokens[i + 1].content for i, token in enumerate(tokens) if token.tag == "h1")
    body = "".join(render_table(block, page["tables"].get(block.heading, {}), page["metrics"])
                   if isinstance(block, Table) else block for block in blocks(tokens))
    return (TEMPLATE.read_text().replace("{{title}}", html.escape(title))
            .replace("{{source}}", html.escape(str(README.relative_to(HERE.parents[1]))))
            .replace("{{body}}", body))


def main() -> None:
    OUT.write_text(build())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
