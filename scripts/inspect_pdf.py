"""Step 3a: Inspect a PDF before ingesting it.

Answers the questions that decide how we process the book:
  - Does every page have a real text layer, or are some pages scanned images (needing OCR)?
  - Are there running headers/footers repeated on every page (noise for retrieval)?
  - Where is the printed page number, and how does it map to the PDF page index?
"""
import re
import sys
from collections import Counter

import pymupdf

path = sys.argv[1]
doc = pymupdf.open(path)

print("== Metadata ==")
for k, v in doc.metadata.items():
    if v:
        print(f"  {k}: {v}")
print(f"  pages: {doc.page_count}")
toc = doc.get_toc()
print(f"  table of contents entries (bookmarks): {len(toc)}")

# --- Text layer check: characters per page and pages with images but no text ---
chars, empty, image_only = [], [], []
first_lines, last_lines = Counter(), Counter()
for i, page in enumerate(doc):
    text = page.get_text("text")
    n = len(text.strip())
    chars.append(n)
    if n < 50:
        empty.append(i + 1)
        if page.get_images():
            image_only.append(i + 1)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        # Strip digits so "CHAPTER III 123" and "CHAPTER III 124" count as the same header
        first_lines[re.sub(r"\d+", "#", lines[0])] += 1
        last_lines[re.sub(r"\d+", "#", lines[-1])] += 1

print("\n== Text layer ==")
print(f"  avg chars/page: {sum(chars) // len(chars)}")
print(f"  pages with <50 chars: {len(empty)} -> {empty[:20]}{' ...' if len(empty) > 20 else ''}")
print(f"  of those, image-only (likely scanned/diagram): {len(image_only)} -> {image_only[:20]}")

print("\n== Most common first lines (possible running headers) ==")
for line, c in first_lines.most_common(6):
    print(f"  {c:4d}x  {line[:80]!r}")
print("\n== Most common last lines (possible footers / page numbers) ==")
for line, c in last_lines.most_common(6):
    print(f"  {c:4d}x  {line[:80]!r}")

print("\n== Sample pages (first/last 3 lines) to map PDF index -> printed page ==")
for idx in [0, 5, 15, 50, 200, len(doc) // 2, len(doc) - 5]:
    if idx >= len(doc):
        continue
    lines = [l.strip() for l in doc[idx].get_text("text").splitlines() if l.strip()]
    print(f"  --- PDF page {idx + 1} ---")
    print(f"    top:    {lines[:3]}")
    print(f"    bottom: {lines[-3:]}")

print("\n== First 25 TOC entries ==")
for level, title, page in toc[:25]:
    print(f"  {'  ' * (level - 1)}{title[:70]}  -> PDF p.{page}")
