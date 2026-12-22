"""Measure how often, and how high, search ranks the page that holds the answer.

Run with: python eval_search.py
"""

import rag
from test_set import TESTS

MAX_K = 10  # how deep to look for the correct page

def main():
    pages = rag.remove_headers(rag.read_pdf("data/policy.pdf"))
    collection = rag.build_index(rag.make_chunks(pages))
    print(f"Settings: embedding {rag.EMBED_MODEL or 'Chroma default (MiniLM)'}, "
          f"chunking by {rag.CHUNKING}, "
          f"chunk size {rag.CHUNK_SIZE}, overlap {rag.CHUNK_OVERLAP}, "
          f"{collection.count()} chunks\n")

    # Questions the policy doesn't answer have no page to find, so skip them.
    tests = [(t["question"], t["pages"]) for t in TESTS if t["pages"]]

    ranks = []
    for question, expected in tests:
        found = rag.search(collection, question, k=MAX_K)
        # Position (1 = top result) of the first chunk that covers a correct page.
        rank = next(
            (i + 1 for i, c in enumerate(found) if rag.chunk_pages(c) & set(expected)),
            None,
        )
        ranks.append(rank)
        label = f"rank {rank}" if rank else "not in top 10"
        print(f"{label:>13} | want {expected} | top 4 {[rag.page_label(c) for c in found[:4]]} | {question}")

    print()
    for k in (4, 6, 10):
        hits = sum(1 for r in ranks if r and r <= k)
        print(f"Hit rate in top {k:>2}: {hits}/{len(tests)} = {hits / len(tests):.0%}")


if __name__ == "__main__":
    main()
