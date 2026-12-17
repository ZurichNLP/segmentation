"""Append a finished pretraining run to the Runs table in experiments/README.md.

Called by `train.py` as the last step of the post-training evaluation, so a run
that completes lands in the table without anyone copying numbers by hand. Every
number comes from a file the evaluation just wrote — nothing is re-scored here:

  * step         `global_step` stored in the selected checkpoint
  * YouTube dev  the JSON `eval_youtube.py --json` writes, raw and filtered
  * DGS          the prediction file, through `benchmark/score.py`, only if it is
                 this run's: its `checkpoint` lies in the run's folder. The file
                 is named by the run id, which has no date, so a file left by an
                 earlier run of the same id would fill the columns otherwise; such
                 a file, or none, leaves them blank

    python experiments/add_result_row.py --run 02_pretrain_youtube-2026.09.14 \\
        --note "weights 2,80,1, 40k steps"

The `change` column is the one thing a script cannot know, so it takes `--note`;
without one the row says so, to be filled in. The rows of this table are scored
with the decoder `b-honouring`, and a row scored that way says nothing about it.
A row scored with another decoder says which in its `change` cell, so that it is
not read against the others: the scores name their decoder, and it is read from
them. A row whose checkpoint was selected on another metric than
`validation_mean_mf1s` names that metric in its `change` cell too, read from the
record of the run that the checkpoint keeps. A run already in the table is left
alone, so re-running is safe. Two runs finishing at once take a file lock rather
than each writing over the other's row.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths

HERE = Path(__file__).resolve().parent
README = HERE / "README.md"

#: the header cell that identifies the pretraining table, and nothing else
TABLE_ANCHOR = "| Filtered YouTube dev |"
METRICS = ("frame_f1", "iou", "percentage", "mf1s")


def _cells(scores: dict | None) -> list[str]:
    if not scores:
        return ["—"] * len(METRICS)
    return [f"{scores[key]:.3f}" for key in METRICS]


#: the decoder of every row of the table so far: a row scored with it says nothing
USUAL_DECODER = "b-honouring"


def decoder_note(youtube: dict, dgs_decode: str | None) -> str:
    """What the `change` cell says about the decoder of a row, or "" for the usual one.

    `youtube` is the JSON of `eval_youtube.py`, whose scores name their decoder
    under `decode`; scores written before they did were all `b-honouring`.
    `dgs_decode` is the `decode` field of the DGS prediction file, by its name of
    today or an earlier one, or None when the row has no DGS scores. When the
    two parts of the row were not decoded alike, each is named.
    """
    from metrics import get_decoder

    on_youtube = sorted({get_decoder(scores.get("decode", USUAL_DECODER)).name
                         for scores in youtube.values()})
    on_dgs = [get_decoder(dgs_decode).name] if dgs_decode else []
    names = sorted(set(on_youtube + on_dgs))
    if names in ([], [USUAL_DECODER]):
        return ""
    if len(names) == 1:
        return f"decoder `{names[0]}`"
    parts = [(", ".join(f"`{name}`" for name in found), where)
             for found, where in ((on_youtube, "YouTube"), (on_dgs, "DGS")) if found]
    return "decoder " + ", ".join(f"{found} on {where}" for found, where in parts)


#: the metric every row of the table so far was selected on: a row selected on it says nothing
USUAL_SELECTION = "validation_mean_mf1s"


def selection_note(monitor: str | None) -> str:
    """What the `change` cell says about the metric that selected the checkpoint, or "".

    `monitor` is `monitor_metric` of the record of the run in the checkpoint, or None
    for a checkpoint without the record, of which nothing is said.
    """
    return "" if monitor in (None, USUAL_SELECTION) else f"selected on `{monitor}`"


def build_row(number: int, run: str, note: str, step: int,
              youtube: dict, dgs: dict | None) -> str:
    cells = [str(number), f"`{run}`", note, f"{step:,}",
             *_cells(youtube.get("filtered")), *_cells(youtube.get("raw")),
             *_cells(dgs)]
    return "| " + " | ".join(cells) + " |"


def insert_row(text: str, run: str, make_row) -> tuple[str, str | None]:
    """Put the row after the last numbered row of the table.

    Returns the new text and the row, or the text unchanged and None when the
    run is already there.
    """
    lines = text.split("\n")
    try:
        start = next(i for i, line in enumerate(lines) if TABLE_ANCHOR in line)
    except StopIteration:
        raise SystemExit(f"no pretraining table (a line containing "
                         f"{TABLE_ANCHOR!r}) in the README")
    end = start
    while end + 1 < len(lines) and lines[end + 1].startswith("|"):
        end += 1
    table = lines[start:end + 1]
    if any(f"`{run}`" in line for line in table):
        return text, None
    numbers = [int(m.group(1)) for line in table
               if (m := re.match(r"\|\s*(\d+)\s*\|", line))]
    row = make_row(max(numbers, default=0) + 1)
    lines.insert(end + 1, row)
    return "\n".join(lines), row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run directory under dist/")
    parser.add_argument("--note", default="",
                        help="the `change` column: what this run does differently")
    parser.add_argument("--youtube", type=Path, default=None,
                        help="eval_youtube.py JSON (default: <run>/youtube_dev.json)")
    parser.add_argument("--dgs", type=Path, default=None,
                        help="DGS validation predictions (default: "
                             "experiments/predictions/<run id>.json), used only "
                             "if its checkpoint lies in the folder of --run")
    parser.add_argument("--readme", type=Path, default=README)
    args = parser.parse_args()

    import torch

    from benchmark.score import score_file
    from experiments.plot_segmentation import newest_checkpoint

    run_dir = paths.output("dist") / args.run
    run_id = args.run.rsplit("-", 1)[0]
    checkpoint = newest_checkpoint(run_dir, "best")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    step = int(state["global_step"])

    youtube_path = args.youtube or run_dir / "youtube_dev.json"
    youtube = json.loads(youtube_path.read_text())
    dgs_path = args.dgs or HERE / "predictions" / f"{run_id}.json"
    dgs = dgs_decode = None
    payload = json.loads(dgs_path.read_text()) if dgs_path.exists() else {}
    if args.run in Path(payload.get("checkpoint", "")).parts:
        dgs = score_file(dgs_path)["levels"].get("phrase")
        # a file without the field was written before 2026-09-09, by upstream's function
        dgs_decode = payload.get("decode", "upstream")
    elif payload:
        print(f"{dgs_path} is not of this run (checkpoint {payload.get('checkpoint')}): "
              f"the DGS columns are left blank")

    note = args.note.strip() or "*(describe the change)*"
    if decoder := decoder_note(youtube, dgs_decode):
        note = f"{note}; {decoder}"
    if selection := selection_note(state.get("run_config", {}).get("monitor_metric")):
        note = f"{note}; {selection}"
    with open(args.readme, "r+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        text, row = insert_row(
            handle.read(), args.run,
            lambda number: build_row(number, args.run, note, step, youtube, dgs))
        if row is None:
            print(f"{args.run} is already in {args.readme.name} — left as is")
            return
        handle.seek(0)
        handle.write(text)
        handle.truncate()
    print(f"added to {args.readme}:\n{row}")


if __name__ == "__main__":
    main()
