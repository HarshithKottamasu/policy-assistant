import bisect
import os
import re

import chromadb
import ollama
from pypdf import PdfReader

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
CHUNKING = "clauses"  # "clauses" splits at numbered clauses; "pages" is the old way
MIN_SECTION = 200  # clauses shorter than this are joined to the next one

# A numbered clause starts with 1-2 digits, a dot, a space, then a capital or digit,
# like "10. Home Care Treatment" or "3. 30-day waiting period".
CLAUSE_START = re.compile(r"(?<!\S)(?=\d{1,2}\. [A-Z0-9])")

# Policies are split into parts like "III - EXCLUSIONS". Each chunk is labelled
# with its part, so the model knows whether a clause is a cover or an exclusion.
PART_HEADING = re.compile(r"(?<!\S)(?:I|II|III|IV|V|VI|VII|VIII|IX|X)\s*[-–]\s*([A-Z]{4,})\b")
TOP_K = 4
LLM_MODEL = "llama3.2"
EMBED_MODEL = "nomic-embed-text"  # set to None to use Chroma's built-in model

# nomic-embed-text works best when told whether a text is a question or a passage.
EMBED_PREFIXES = {"nomic-embed-text": ("search_query: ", "search_document: ")}
NOT_FOUND = "I couldn't find this in the policy."

# People ask "is a nose job covered?" but policies say "cosmetic or plastic surgery".
# When True, the model also rewrites each question in policy wording for search.
REWRITE_QUERIES = False

REWRITE_PROMPT = """Rewrite this question about a health insurance policy as a search
query, using the formal words an insurance policy document would use.
Keep the meaning. Reply with the search query only, on one line.

Question: {question}
Search query:"""

PROMPT = """You help people understand their health insurance policy.
Answer the question using ONLY the policy extracts below.
Each extract starts with its page number, like [Page 11] or [Pages 11-12],
then the policy section and clause it comes from, like [EXCLUSIONS > Maternity].

Rules:
- Extracts from the EXCLUSIONS section list things the policy does NOT pay for.
- DEFINITIONS only explain words. For amounts, limits and time periods,
  use the clause that states them.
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


def split_spans(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Return (start, end) positions of overlapping pieces, never cutting a word."""
    spans = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        spans.append((start, end))
        if end == len(text):
            break
        start = end - overlap
    return spans


def clause_title(section):
    """Return a clause's title, like "Delivery and New Born", or "" if none."""
    match = re.match(r"\d{1,2}\. ([^:–]{3,70}?)(?::| –| A\. | i\. )", section)
    return match.group(1).strip() if match else ""


def make_chunks(pages):
    """Split the policy into chunks, each with the pages it comes from."""
    # Join all pages into one text, remembering where each page starts.
    text, page_starts, page_numbers = "", [], []
    for number, page_text in pages:
        page_starts.append(len(text))
        page_numbers.append(number)
        text += page_text + " "

    def page_at(position):
        return page_numbers[bisect.bisect_right(page_starts, position) - 1]

    parts = [(m.start(), m.group(1)) for m in PART_HEADING.finditer(text)]

    def part_at(position):
        """Return the part a position falls in, like "EXCLUSIONS", or ""."""
        before = [name for start, name in parts if start <= position]
        return before[-1] if before else ""

    # Cut points: every numbered clause, or every page in the old mode.
    if CHUNKING == "clauses":
        cuts = [m.start() for m in CLAUSE_START.finditer(text)]
    else:
        cuts = page_starts
    cuts = sorted({0, *cuts, len(text)})

    sections = []
    for start, end in zip(cuts, cuts[1:]):
        previous_is_short = sections and start - sections[-1][0] < MIN_SECTION
        if CHUNKING == "clauses" and previous_is_short and end - sections[-1][0] <= CHUNK_SIZE:
            sections[-1] = (sections[-1][0], end)
        else:
            sections.append((start, end))

    chunks = []
    for start, end in sections:
        section = text[start:end]
        title = clause_title(section) if CHUNKING == "clauses" else ""
        for s, e in split_spans(section):
            body = section[s:e].strip()
            if not body:
                continue
            label = " > ".join(x for x in (part_at(start + s), title) if x)
            if label:  # every piece says which part and clause it belongs to
                body = f"[{label}] {body}"
            chunks.append({
                "page": page_at(start + s),
                "end_page": page_at(start + e - 1),
                "text": body,
            })
    return chunks


def page_label(chunk):
    """Return "Page 11" or "Pages 11-12" for a chunk."""
    if chunk["page"] == chunk["end_page"]:
        return f"Page {chunk['page']}"
    return f"Pages {chunk['page']}-{chunk['end_page']}"


def chunk_pages(chunk):
    """Return every page number a chunk covers."""
    return set(range(chunk["page"], chunk["end_page"] + 1))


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
            metadatas=[{"page": c["page"], "end_page": c["end_page"]} for c in batch],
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
        {"text": text, "page": meta["page"], "end_page": meta["end_page"], "distance": distance}
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def rewrite_query(question):
    """Return the question rewritten in policy wording, for search only."""
    reply = ask_llm(REWRITE_PROMPT.format(question=question))
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    return lines[0].strip('"') if lines else question


def retrieve(collection, question, k=TOP_K):
    """Search with the question and, if enabled, its policy-wording rewrite.

    The model's outside knowledge only shapes the search. The answer still
    comes only from the policy text that is found.
    """
    if not REWRITE_QUERIES:
        return search(collection, question, k)
    found = search(collection, question, k) + search(collection, rewrite_query(question), k)
    best = {}
    for chunk in found:  # the same chunk can be found twice; keep its best score
        if chunk["text"] not in best or chunk["distance"] < best[chunk["text"]]["distance"]:
            best[chunk["text"]] = chunk
    return sorted(best.values(), key=lambda c: c["distance"])[:k]


def ask_llm(prompt):
    """Send a prompt to the local language model and return its reply."""
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
         options={"temperature": 0, "seed": 42},
    )
    return response["message"]["content"]


def answer(collection, question):
    """Find the relevant chunks, then ask the model to answer from them."""
    chunks = retrieve(collection, question)
    context = "\n\n".join(f"[{page_label(c)}] {c['text']}" for c in chunks)
    reply = ask_llm(PROMPT.format(context=context, question=question, not_found=NOT_FOUND))
    return reply, chunks


def cited_pages(reply):
    """Return the page numbers an answer cites, like "Page 11" or "Pages 11-12"."""
    pages = set()
    for first, last in re.findall(r"Pages? (\d+)(?:\s*[-–]\s*(\d+))?", reply):
        pages.update(range(int(first), int(last or first) + 1))
    return pages


def check_citations(reply, chunks):
    """Return a list of problems with the page numbers the model cited."""
    if NOT_FOUND in reply:
        return []
    cited = cited_pages(reply)
    searched = set().union(*(chunk_pages(c) for c in chunks))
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
        print("Pages searched:", [page_label(c) for c in chunks])
        print(reply)
        for problem in check_citations(reply, chunks):
            print("WARNING:", problem)