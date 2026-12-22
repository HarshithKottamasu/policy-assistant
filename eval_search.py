"""Measure how often, and how high, search ranks the text that holds the answer.

Run with: python eval_search.py
"""

import rag
from test_set import TESTS

MAX_K = 10  # how deep to look for the answer


def has_evidence(chunk, evidence):
    """True if the chunk contains any of the exact policy phrases."""
    text = " ".join(chunk["text"].split()).lower()
    return any(phrase.lower() in text for phrase in evidence)


def evidence_rank(chunks, evidence):
    """Position (1 = top result) of the first chunk holding the answer, or None."""
    return next((i + 1 for i, c in enumerate(chunks) if has_evidence(c, evidence)), None)


def main():
    pages = rag.remove_headers(rag.read_pdf("data/policy.pdf"))
    collection = rag.build_index(rag.make_chunks(pages))
    print(f"Settings: embedding {rag.EMBED_MODEL or 'Chroma default (MiniLM)'}, "
          f"chunking by {rag.CHUNKING}, rewrite {rag.REWRITE_QUERIES}, "
          f"chunk size {rag.CHUNK_SIZE}, overlap {rag.CHUNK_OVERLAP}, "
          f"{collection.count()} chunks\n")

    # Questions the policy doesn't answer have nothing to find, so skip them.
    tests = [t for t in TESTS if t["evidence"]]

    ranks = []
    for test in tests:
        found = rag.retrieve(collection, test["question"], k=MAX_K)
        rank = evidence_rank(found, test["evidence"])
        ranks.append(rank)
        label = f"rank {rank}" if rank else "not in top 10"
        print(f"{label:>13} | top 4 {[rag.page_label(c) for c in found[:4]]} | {test['question']}")
        if rag.REWRITE_QUERIES:
            print(f"{'':>13} | searched as: {rag.rewrite_query(test['question'])}")

    print()
    for k in (4, 6, 10):
        hits = sum(1 for r in ranks if r and r <= k)
        print(f"Hit rate in top {k:>2}: {hits}/{len(tests)} = {hits / len(tests):.0%}")


if __name__ == "__main__":
    main()