"""What the scripts say of each decoder: the caption of the figures and the help of --decode.

Both are built from the decoders (`rule` and `source` of each class in
`metrics/decoders.py`), so a decoder added without its rule fails here.

    cd segment-any-sign && pytest tests/test_decoder_texts.py
"""

import sys

import pytest

from tests.test_locations import UPSTREAM, needs


def test_every_decoder_has_a_rule_and_a_caption_that_says_it():
    from experiments.plot_segmentation import caption_of
    from metrics import DECODERS

    for name, decoder in DECODERS.items():
        assert decoder.rule, name
        caption = caption_of("pred", [{"decode": name}])
        assert name in caption and caption.endswith(f": {decoder.rule}.")


def help_of(module: str, monkeypatch, capsys) -> str:
    """What `python <script> --help` prints, on one line."""
    import importlib

    monkeypatch.setenv("COLUMNS", "100000")          # argparse wraps no line
    monkeypatch.setattr(sys, "argv", [module, "--help"])
    if module == "experiments.train":
        from experiments.train import project_parser

        return " ".join(project_parser().format_help().split())
    with pytest.raises(SystemExit):
        importlib.import_module(module).main()
    return " ".join(capsys.readouterr().out.split())


@needs(*UPSTREAM)
@pytest.mark.parametrize("module", ["benchmark.predict_2026", "benchmark.score",
                                    "benchmark.redecode", "experiments.eval_youtube",
                                    "experiments.plot_segmentation", "experiments.train"])
def test_the_help_of_decode_names_every_decoder_and_its_rule(module, monkeypatch, capsys):
    from metrics import DECODERS

    shown = help_of(module, monkeypatch, capsys)
    for name, decoder in DECODERS.items():
        assert f"{name}: {decoder.rule}" in shown, name
        for alias in decoder.aliases:
            assert f"'{alias}' for {name}" in shown, alias
