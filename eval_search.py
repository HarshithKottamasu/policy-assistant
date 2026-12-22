"""Measure how often, and how high, search ranks the page that holds the answer.

Run with: python eval_search.py
"""

import rag

MAX_K = 10  # how deep to look for the correct page

# (question, pages where the answer is). Checked by hand against the PDF.
TESTS = [
    ("Is air ambulance covered, and up to what amount?", [11]),
    ("How many days of pre-hospitalization expenses are covered?", [11]),
    ("How many days of post-hospitalization expenses are covered?", [11]),
    ("What type of hospital room is covered?", [9]),
    ("What is the limit for home care treatment?", [11]),
    ("Is tele-consultation limited?", [17]),
    ("Is there automatic restoration of the sum insured?", [13]),
    ("What is the waiting period for pre-existing diseases?", [31]),
    ("Is any illness covered in the first 30 days?", [32]),
    ("What is the waiting period for delivery expenses?", [14]),
    ("What is the waiting period for bariatric surgery?", [15]),
    ("How much is paid per outpatient consultation?", [15]),
    ("How much hospital cash is paid per day for Rs. 5 lakh cover?", [18]),
    ("Is there a co-payment?", [39]),
    ("How soon must I inform the insurer about emergency hospitalization?", [38]),
    ("How long do I have to file a reimbursement claim?", [37]),
    ("What is the grace period for renewal?", [41]),
    ("What cumulative bonus do I get with Rs. 5 lakh cover?", [12]),
    ("Is a planned knee replacement covered from day one?", [31, 32]),
    ("How many days do I have to cancel a new policy and get a refund?", [42]),
    ("Is a nose job covered?", [33]),
    ("Does it pay for IVF?", [34]),
    ("Can I get treated abroad?", [44]),
]


def main():
    pages = rag.remove_headers(rag.read_pdf("data/policy.pdf"))
    collection = rag.build_index(rag.make_chunks(pages))
    print(f"Settings: embedding {rag.EMBED_MODEL or 'Chroma default (MiniLM)'}, "
          f"chunking by {rag.CHUNKING}, "
          f"chunk size {rag.CHUNK_SIZE}, overlap {rag.CHUNK_OVERLAP}, "
          f"{collection.count()} chunks\n")

    ranks = []
    for question, expected in TESTS:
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
        print(f"Hit rate in top {k:>2}: {hits}/{len(TESTS)} = {hits / len(TESTS):.0%}")


if __name__ == "__main__":
    main()
