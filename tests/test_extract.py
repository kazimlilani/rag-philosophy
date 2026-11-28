"""Unit tests for extract.py: text cleaning and printed-page numbering. No LLM, no index.

Run:  uv run pytest tests/test_extract.py -v
"""
import re

import pytest

from rag_philosophy.extract import clean, extract, fix_mojibake

PDF = "data/history-of-western-philosophy.pdf"


@pytest.fixture(scope="module")
def segments():
    """Extract once for the whole file (about 2 s), then reuse in every test."""
    return extract(PDF)


def page_of(segments, pdf_page):
    """(printed_page, page_inferred) of the first segment on a PDF page."""
    seg = next(s for s in segments if s.pdf_page == pdf_page)
    return seg.printed_page, seg.page_inferred


# --- clean(): pure function, tested with hand-written inputs ---------------------------

def test_clean_rejoins_hyphenated_line_break():
    assert clean(["it ap-", "pears to be so"]) == "it appears to be so"


def test_clean_keeps_hyphen_before_capital():
    # "Graeco-" + "Roman" is a real compound, not a line-break hyphen
    assert clean(["the Graeco-", "Roman world"]) == "the Graeco-Roman world"


def test_clean_joins_wrapped_lines_with_space():
    assert clean(["the soul is", "immortal"]) == "the soul is immortal"


def test_clean_paragraph_break_on_trailing_space_after_full_stop():
    assert clean(["End of paragraph. ", "New paragraph"]) == "End of paragraph.\nNew paragraph"


def test_clean_fixes_bracket_spacing():
    assert clean(["Frederick II ( 1195-1250)"]) == "Frederick II (1195-1250)"


@pytest.mark.parametrize(
    "garbled, fixed",
    [
        ("AbÃ©lard", "Abélard"),
        ("ManichÃ¦ans", "Manichæans"),
        ("protÃ©gÃ©", "protégé"),
        ("only Â£100 a year", "only £100 a year"),
        ("Â§ 4", "§ 4"),
        ("from 750 to 550 B.C., â€ while", "from 750 to 550 B.C., † while"),
        ("â € Beloch, Griechische", "† Beloch, Griechische"),
        ("â € ¡ Rostovtseff", "‡ Rostovtseff"),
        ("â€¡ Ibid.", "‡ Ibid."),
        ("a moral fanatic Ã la Rousseau", "a moral fanatic à la Rousseau"),
        ("plain text, café, naïve", "plain text, café, naïve"),  # correct text is untouched
    ],
)
def test_fix_mojibake(garbled, fixed):
    assert fix_mojibake(garbled) == fixed


def test_extracted_text_has_no_mojibake(segments):
    leftovers = [s.id for s in segments if re.search(r"Ã|Â|â€", s.text)]
    assert not leftovers, f"{len(leftovers)} segments still garbled, e.g. {leftovers[:5]}"


# --- extract(): page numbering on the real PDF -----------------------------------------

def test_first_and_last_printed_pages(segments):
    numbered = [s.printed_page for s in segments if s.printed_page is not None]
    assert numbered[0] == 3, "Chapter I starts on printed page 3 (per the table of contents)"
    assert numbered[-1] == 835


def test_toc_and_index_are_skipped(segments):
    assert min(s.pdf_page for s in segments) == 9, "PDF 1-8 are cover, title and contents"
    assert max(s.pdf_page for s in segments) == 824, "the index starts at PDF 825"


def test_front_matter_has_no_printed_page(segments):
    preface = [s for s in segments if s.chapter == "PREFACE"]
    assert preface and all(s.printed_page is None for s in preface)


@pytest.mark.parametrize(
    "pdf_page, printed, inferred",
    [
        (21, 3, True),     # Chapter I, before the first marker: counted back from -12-
        (30, 12, False),   # first explicit "-12-" marker
        (32, 14, True),    # PDF 32-46 have no markers: inferred 14-28
        (46, 28, True),
        (47, 29, False),   # markers resume
        (51, 33, False),   # Pythagoras, "what has all this to do with mathematics?"
    ],
)
def test_known_page_mappings(segments, pdf_page, printed, inferred):
    assert page_of(segments, pdf_page) == (printed, inferred)


def test_printed_pages_never_go_backwards(segments):
    pages = [s.printed_page for s in segments if s.printed_page is not None]
    backwards = [(a, b) for a, b in zip(pages, pages[1:]) if b < a]
    assert not backwards, f"page numbers went backwards: {backwards[:5]}"


def test_chapter_tagging(segments):
    seg = next(s for s in segments if s.printed_page == 33 and s.kind == "body")
    assert seg.chapter == "CHAPTER III Pythagoras"
    assert seg.part == "Part I. The Pre-Socratics"


def test_footnotes_are_separated(segments):
    note = next(s for s in segments if s.pdf_page == 51 and s.kind == "footnote")
    assert note.text == "* Early Greek Philosophy, p. 108."
