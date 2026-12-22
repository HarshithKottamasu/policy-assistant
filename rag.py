import os
import re

import chromadb
from pypdf import PdfReader

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4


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


def build_index(chunks):
    """Embed every chunk and store it in ChromaDB with its page number."""
    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        "policy", metadata={"hnsw:space": "cosine"}
    )
    for i in range(0, len(chunks), 100):
        batch = chunks[i:i + 100]
        collection.add(
            ids=[f"chunk-{i + j}" for j in range(len(batch))],
            documents=[c["text"] for c in batch],
            metadatas=[{"page": c["page"]} for c in batch],
        )
    return collection


def search(collection, question, k=TOP_K):
    """Return the k chunks closest in meaning to the question."""
    result = collection.query(query_texts=[question], n_results=k)
    return [
        {"text": text, "page": meta["page"], "distance": distance}
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


if __name__ == "__main__":
    pages = remove_headers(read_pdf("data/policy.pdf"))
    collection = build_index(make_chunks(pages))
    print("Chunks stored:", collection.count())

    questions = [
        "How many days can I take to cancel a new policy and get a refund?",
        "Is air ambulance covered?",
        "Is a planned knee replacement covered from day one?",
    ]
    for question in questions:
        print(f"\n=== {question}")
        for r in search(collection, question):
            print(f"Page {r['page']} | distance {r['distance']:.2f} | {r['text'][:120]}")