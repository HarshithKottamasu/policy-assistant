from pypdf import PdfReader


def read_pdf(file):
    """Return a list of (page_number, text), skipping pages without text."""
    pages = []
    for number, page in enumerate(PdfReader(file).pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append((number, text))
    return pages


if __name__ == "__main__":
    pages = read_pdf("data/policy.pdf")
    print("Pages with text:", len(pages))
    print("Total characters:", sum(len(text) for _, text in pages))

    if pages:
        for number, text in (pages[0], pages[len(pages) // 2]):
            print(f"\n--- Page {number} ---")
            print(text[:500])