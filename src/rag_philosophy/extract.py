"""Step 3b: Extract clean, page-tagged text segments from the Russell PDF.

Output: one JSON object per line (JSONL), each a "segment" = the text from one PDF page
that belongs to one printed page, with metadata used later for citations:

    {"id": "p0047-s1", "pdf_page": 47, "printed_page": 29, "page_inferred": false,
     "part": "Part I. The Pre-Socratics", "chapter": "CHAPTER III Pythagoras",
     "kind": "body", "text": "..."}

Why segments (and not whole pages)? A PDF page in this file can contain the end of one
printed page and the start of the next (the printed number appears as a "-33-" line).
Splitting at those markers lets every sentence carry its exact printed page.

Run:  uv run python -m rag_philosophy.extract data/history-of-western-philosophy.pdf
"""
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

# Layout facts discovered with scripts/inspect_pdf.py (specific to this PDF).
FIRST_CONTENT_PDF_PAGE = 9  # 1 = cover, 2 = title, 3-8 = table of contents
INDEX_HEADING = re.compile(r"^\s*INDEX\s*$", re.M)  # everything from here on is skipped

PAGE_MARKER = re.compile(r"^-(\d+)-$")  # printed page number line, e.g. "-33-"
FOOTNOTE_RULE = re.compile(r"^_{5,}$")  # "____________________" separates footnotes
CHAPTER = re.compile(r"^CHAPTER [IVXL]+\b.*")
PART = re.compile(r"^Part [IVX]+\..*")
FRONT_MATTER = re.compile(r"^(PREFACE|INTRODUCTION)$")
BOOK_START = "Part I. The Pre-Socratics"  # printed (Arabic) page numbering starts here


@dataclass
class Segment:
    id: str
    pdf_page: int
    printed_page: int | None  # None = front matter with Roman-numeral pages
    page_inferred: bool  # True when the PDF lacks a "-N-" marker and we computed it
    part: str | None
    chapter: str | None
    kind: str  # "body" or "footnote"
    text: str


MOJIBAKE_PAIR = re.compile(r"[ÂÃ][ -¿ŒœŠšŸŽžƒˆ˜–-™]")


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 text that was decoded as Windows-1252 somewhere in the PDF's history.

    "AbÃ©lard" -> "Abélard", "Â§" -> "§", and the footnote daggers, which the PDF often
    splits with spaces: "â€¡" / "â € ¡" -> "‡", "â€" / "â € " -> "†".
    """
    text = re.sub(r"â\s?€\s?¡", "‡", text)
    text = re.sub(r"â\s?€", "†", text)
    text = re.sub(r"Ã(?= )", "à", text)  # "à" = C3 A0; the PDF turned A0 into a plain space

    def repair(m: re.Match) -> str:
        try:
            return m.group(0).encode("cp1252").decode("utf-8")
        except UnicodeError:
            return m.group(0)  # not actually mojibake: leave it alone

    text = MOJIBAKE_PAIR.sub(repair, text)
    return re.sub(r"Â(?=\s)", "", text)  # stray "Â" left by a non-breaking space


def clean(lines: list[str]) -> str:
    """Turn PDF lines into readable paragraphs.

    - A line ending in "-" followed by a lowercase word is a hyphenated line break: rejoin it.
      Followed by a capital or digit, it is a real compound ("Graeco-Roman"): keep the hyphen.
    - In this PDF, a line with a trailing space after sentence punctuation ends a paragraph;
      any other line break is just text wrapping and becomes a space.
    """
    out = ""
    for raw in lines:
        line = raw.rstrip()
        if not line:
            continue
        if out.endswith("-") and line[:1].islower():
            out = out[:-1] + line.lstrip()  # "ap-" + "pears" -> "appears"
        elif out.endswith("-") and line[:1].isupper() or out.endswith("-") and line[:1].isdigit():
            out += line.lstrip()  # "Graeco-" + "Roman" -> "Graeco-Roman" (real compound)
        elif out.endswith("\n") or not out:
            out += line.lstrip()
        else:
            out += " " + line.lstrip()
        if raw.endswith(" ") and line[-1:] in '.?!:"\'':
            out += "\n"
    out = fix_mojibake(out)
    out = re.sub(r"\( ", "(", out).replace(" )", ")")  # "( 1195-1250)" -> "(1195-1250)"
    return re.sub(r"[ \t]+", " ", out).strip()


def extract(pdf_path: Path) -> list[Segment]:
    doc = pymupdf.open(pdf_path)
    pages = [p.get_text("text") for p in doc]

    # Stop before the index.
    last_pdf_page = next(
        (i for i in range(FIRST_CONTENT_PDF_PAGE, len(pages) + 1) if INDEX_HEADING.search(pages[i - 1])),
        len(pages) + 1,
    ) - 1

    # Pass 1: split every PDF page at its "-N-" markers into pieces.
    # Each piece: (pdf_page, lines, closing_marker or None).
    pieces: list[tuple[int, list[str], int | None]] = []
    for pdf_page in range(FIRST_CONTENT_PDF_PAGE, last_pdf_page + 1):
        buf: list[str] = []
        for raw in pages[pdf_page - 1].splitlines():
            m = PAGE_MARKER.match(raw.strip())
            if m:
                pieces.append((pdf_page, buf, int(m.group(1))))
                buf = []
            else:
                buf.append(raw)
        if any(l.strip() for l in buf):
            pieces.append((pdf_page, buf, None))  # text continuing onto the next printed page

    # Pass 2: assign printed page numbers.
    # A piece closed by "-N-" is printed page N (exact). An unclosed piece is the page after
    # the last known one; a PDF page with no marker at all (e.g. PDF 32-46) still counts as
    # one printed page, so we advance the counter at the end of it (inferred).
    # Pages before the first marker are numbered backwards from it, starting at BOOK_START.
    first_marker_idx = next(i for i, p in enumerate(pieces) if p[2] is not None)
    book_start_idx = next(
        i for i, p in enumerate(pieces) if any(l.strip() == BOOK_START for l in p[1])
    )

    numbers: list[tuple[int | None, bool]] = [(None, False)] * len(pieces)
    first_marker_pdf, first_marker_no = pieces[first_marker_idx][0], pieces[first_marker_idx][2]
    for i in range(book_start_idx, first_marker_idx + 1):
        pdf_page, _, marker = pieces[i]
        numbers[i] = (marker, False) if marker else (first_marker_no - (first_marker_pdf - pdf_page), True)

    last = first_marker_no
    for i in range(first_marker_idx + 1, len(pieces)):
        pdf_page, _, marker = pieces[i]
        if marker is not None:
            numbers[i] = (marker, False)
            last = marker
        else:
            numbers[i] = (last + 1, True)
            page_has_marker = any(p[2] is not None for p in pieces if p[0] == pdf_page)
            if not page_has_marker:
                last += 1
    # An unclosed piece that a later marker on the next page confirms is not really "inferred":
    # e.g. bottom of PDF 50 (after -32-) continues as page 33 and PDF 51 ends with -33-.
    for i in range(len(pieces) - 1):
        n, inferred = numbers[i]
        if inferred and n is not None and numbers[i + 1] == (n, False):
            numbers[i] = (n, False)

    # Pass 3: track part/chapter headings, split footnotes, clean text.
    segments: list[Segment] = []
    part = chapter = None
    counter: dict[int, int] = {}
    for (pdf_page, lines, _), (printed, inferred) in zip(pieces, numbers):
        body: list[str] = []
        notes: list[str] = []
        target = body
        for raw in lines:
            s = raw.strip()
            if PART.match(s):
                part, chapter = s, None
            elif CHAPTER.match(s) or FRONT_MATTER.match(s):
                chapter = s
            if FOOTNOTE_RULE.match(s):
                target = notes  # everything after the rule (on this piece) is footnotes
                continue
            target.append(raw)

        for kind, chunk_lines in (("body", body), ("footnote", notes)):
            text = clean(chunk_lines)
            if not text:
                continue
            counter[pdf_page] = counter.get(pdf_page, 0) + 1
            segments.append(
                Segment(
                    id=f"p{pdf_page:04d}-s{counter[pdf_page]}",
                    pdf_page=pdf_page,
                    printed_page=printed,
                    page_inferred=inferred,
                    part=part,
                    chapter=chapter,
                    kind=kind,
                    text=text,
                )
            )
    return segments


def main() -> None:
    pdf_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/history-of-western-philosophy.pdf")
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "data/processed/segments.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    segments = extract(pdf_path)
    with out_path.open("w") as f:
        for seg in segments:
            f.write(json.dumps(asdict(seg), ensure_ascii=False) + "\n")

    body = [s for s in segments if s.kind == "body"]
    numbered = [s for s in segments if s.printed_page is not None]
    print(f"segments: {len(segments)}  (body {len(body)}, footnotes {len(segments) - len(body)})")
    print(f"PDF pages: {segments[0].pdf_page}-{segments[-1].pdf_page}")
    print(f"printed pages: {numbered[0].printed_page}-{numbered[-1].printed_page}, "
          f"inferred on {sum(s.page_inferred for s in segments)} segments")
    print(f"chapters found: {len({s.chapter for s in segments if s.chapter})}")
    print(f"total characters: {sum(len(s.text) for s in segments):,}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
