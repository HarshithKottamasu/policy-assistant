import os
import re

from pypdf import PdfReader

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def read_pdf(file):
    """Return a list of (page_number, text), skipping pages without text."""
    pages = []
    for number, page in enumerate(PdfReader(file).pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append((number, text))
    return pages


def remove_headers(pages):
    """Remove the printed page number and the header repeated on every page."""
    pages = [(n, re.sub(r"^\d+ / \d+ ", "", text)) for n, text in pages]

    # Compare only the middle pages, because covers often have no header.
    quarter = len(pages) // 4
    middle = [text for _, text in pages[quarter:len(pages) - quarter]]
    if len(middle) < 3:
        return pages

    shared = os.path.commonprefix(middle)
    header = shared[:shared.rfind(" ") + 1]
    if len(header) < 20:
        return pages
    return [(n, text.removeprefix(header)) for n, text in pages]


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks without cutting a word at the end."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return chunks


def make_chunks(pages):
    """Return a list of chunks, each with its page number."""
    return [
        {"page": number, "text": chunk}
        for number, text in pages
        for chunk in split_text(text)
    ]


if __name__ == "__main__":
    pages = remove_headers(read_pdf("data/policy.pdf"))
    chunks = make_chunks(pages)

    print("Characters after cleaning:", sum(len(text) for _, text in pages))
    print("Chunks:", len(chunks))
    print("Longest chunk:", max(len(c["text"]) for c in chunks))
    print("Headers left:", sum("POLICY WORDINGS Star" in c["text"] for c in chunks))

    for chunk in [c for c in chunks if c["page"] == 32][:2]:
        print(f"\n--- Page {chunk['page']}, {len(chunk['text'])} characters ---")
        print(chunk["text"])