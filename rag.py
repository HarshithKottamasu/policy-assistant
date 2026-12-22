import os
import re

import chromadb
import ollama
from pypdf import PdfReader

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
LLM_MODEL = "llama3.2"
EMBED_MODEL = "nomic-embed-text"  # set to None to use Chroma's built-in model

# nomic-embed-text works best when told whether a text is a question or a passage.
EMBED_PREFIXES = {"nomic-embed-text": ("search_query: ", "search_document: ")}
NOT_FOUND = "I couldn't find this in the policy."

PROMPT = """You help people understand their health insurance policy.
Answer the question using ONLY the policy extracts below.
Each extract starts with its page number, like [Page 11].

Rules:
- Use short, plain language.
- End every fact with its page number, like (Page 11).
- If the extracts do not answer the question, reply exactly:
  "{not_found}"
- Do not use outside knowledge about insurance.

Policy extracts:
{context}

Question: {question}
Answer:"""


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


def embed(texts, kind):
    """Turn texts into vectors with the Ollama embedding model.

    kind is "query" for questions and "document" for policy chunks.
    """
    query_prefix, document_prefix = EMBED_PREFIXES.get(EMBED_MODEL, ("", ""))
    prefix = query_prefix if kind == "query" else document_prefix
    response = ollama.embed(model=EMBED_MODEL, input=[prefix + t for t in texts])
    return response["embeddings"]


def build_index(chunks, name="policy"):
    """Embed every chunk and store it in ChromaDB with its page number."""
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name, metadata={"hnsw:space": "cosine"}
    )
    if collection.count() > 0:  # this PDF was already indexed
        return collection
    for i in range(0, len(chunks), 100):
        batch = chunks[i:i + 100]
        documents = [c["text"] for c in batch]
        collection.add(
            ids=[f"chunk-{i + j}" for j in range(len(batch))],
            documents=documents,
            metadatas=[{"page": c["page"]} for c in batch],
            embeddings=embed(documents, "document") if EMBED_MODEL else None,
        )
    return collection


def search(collection, question, k=TOP_K):
    """Return the k chunks closest in meaning to the question."""
    if EMBED_MODEL:
        result = collection.query(
            query_embeddings=embed([question], "query"), n_results=k
        )
    else:
        result = collection.query(query_texts=[question], n_results=k)
    return [
        {"text": text, "page": meta["page"], "distance": distance}
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def ask_llm(prompt):
    """Send a prompt to the local language model and return its reply."""
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return response["message"]["content"]


def answer(collection, question):
    """Find the relevant chunks, then ask the model to answer from them."""
    chunks = search(collection, question)
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in chunks)
    reply = ask_llm(PROMPT.format(context=context, question=question, not_found=NOT_FOUND))
    return reply, chunks


def check_citations(reply, chunks):
    """Return a list of problems with the page numbers the model cited."""
    if NOT_FOUND in reply:
        return []
    cited = {int(n) for n in re.findall(r"Page (\d+)", reply)}
    searched = {c["page"] for c in chunks}
    if not cited:
        return ["The answer cites no page."]
    wrong = sorted(cited - searched)
    if wrong:
        return [f"Cited page(s) {wrong} were not in the search results {sorted(searched)}."]
    return []


if __name__ == "__main__":
    pages = remove_headers(read_pdf("data/policy.pdf"))
    collection = build_index(make_chunks(pages))
    print("Chunks stored:", collection.count())

    questions = [
        "Is air ambulance covered, and up to what amount?",
        "How many days do I have to cancel a new policy and get a refund?",
        "Does this policy cover my car if it is damaged?",
    ]
    for question in questions:
        reply, chunks = answer(collection, question)
        print(f"\n=== {question}")
        print("Pages searched:", [c["page"] for c in chunks])
        print(reply)
        for problem in check_citations(reply, chunks):
            print("WARNING:", problem)