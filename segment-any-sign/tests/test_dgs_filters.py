"""The filters of the DGS loader, which both of its routes, TFDS and archive, apply.

The documents left out (`EXCLUDED_IDS`, and the jokes, `_is_joke`), and the sentences
kept for a signer (`_signer_sentences`), on input written by hand.

    cd segment-any-sign && pytest tests/test_dgs_filters.py
"""

from tests.test_locations import UPSTREAM, needs


@needs(*UPSTREAM)
def test_the_excluded_documents_are_upstreams():
    """One list in the loader, as the TFDS route needs it in sas2023: upstream's, so that a
    document upstream adds to its list fails here."""
    from datasets.public_dgs_corpus import load

    from sign_language_segmentation.datasets.dgs.dataset import EXCLUDED_IDS

    assert len(load.EXCLUDED_IDS) == len(set(load.EXCLUDED_IDS))
    assert set(load.EXCLUDED_IDS) == EXCLUDED_IDS


def test_a_signer_keeps_the_sentences_that_have_glosses_in_seconds():
    from datasets.public_dgs_corpus.load import _signer_sentences

    sentences = [
        {"participant": "A", "start": 1000, "end": 2500,
         "glosses": [{"start": 1100, "end": 1400}, {"start": 1500, "end": 2400}]},
        {"participant": "A", "start": 3000, "end": 3500, "glosses": []},
        {"participant": "B", "start": 2000, "end": 2600, "glosses": [{"start": 2100, "end": 2200}]},
    ]
    assert _signer_sentences(sentences, "a") == [
        {"start_time": 1.0, "end_time": 2.5,
         "glosses": [{"start_time": 1.1, "end_time": 1.4}, {"start_time": 1.5, "end_time": 2.4}]}]
    assert _signer_sentences(sentences, "b") == [
        {"start_time": 2.0, "end_time": 2.6, "glosses": [{"start_time": 2.1, "end_time": 2.2}]}]


def test_a_document_tagged_as_a_joke_is_one(tmp_path):
    from datasets.public_dgs_corpus.load import _is_joke

    joke, story = tmp_path / "joke.cmdi", tmp_path / "story.cmdi"
    joke.write_text("<cmdp:Content>\n  <cmdp:Task>Joke</cmdp:Task>\n</cmdp:Content>\n")
    story.write_text("<cmdp:Content>\n  <cmdp:Task>Story</cmdp:Task>\n</cmdp:Content>\n")
    assert _is_joke(str(joke))
    assert not _is_joke(str(story))
