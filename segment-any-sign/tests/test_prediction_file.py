"""The format of a prediction file, `benchmark/prediction_file.py`.

    cd segment-any-sign && pytest tests/test_prediction_file.py
"""

from itertools import pairwise

import numpy as np
import pytest


@pytest.mark.parametrize("seed", range(5))
def test_rle_and_unrle_are_each_others_inverse(seed):
    from benchmark.prediction_file import rle, unrle

    labels = np.random.default_rng(seed).integers(0, 3, size=200)
    assert np.array_equal(unrle(rle(labels)), labels)
    runs = rle(labels)
    assert rle(unrle(runs)) == runs
    # one run for each change of value, never two runs of one value side by side
    assert all(a[0] != b[0] for a, b in pairwise(runs))


def test_a_record_has_its_fields_in_the_order_of_a_file():
    from benchmark.prediction_file import new_record

    assert list(new_record("a", 10, 50.0)) == [
        "id", "num_frames", "fps", "gold_ms", "gold", "pred", "gold_bio", "pred_bio"]
    assert list(new_record("a", 10, "289/12", {"annotator": "ME"})) == [
        "id", "num_frames", "fps", "group", "gold_ms", "gold", "pred", "gold_bio", "pred_bio"]


def test_the_names_of_the_files():
    from benchmark.prediction_file import default_name, run_file_name

    assert default_name("dgs_corpus", "validation", "2026") == "dgs_validation_2026.json"
    assert default_name("signsuisse", "test", "2023_E4s-1") == "signsuisse_test_2023_E4s-1.json"
    assert run_file_name("dgs_corpus", "06_dgs_control_s42-2026.11.27") == "06_dgs_control_s42.json"
    assert (run_file_name("signsuisse", "06_dgs_control_s42-2026.11.27")
            == "signsuisse_06_dgs_control_s42.json")


def test_a_file_without_a_decoder_names_upstream():
    from benchmark.prediction_file import decoder_named

    assert decoder_named({"clips": []}) == "upstream"
    assert decoder_named({"decode": "b-ignoring", "clips": []}) == "b-ignoring"
