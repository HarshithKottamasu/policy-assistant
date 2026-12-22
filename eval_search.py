"""Measure how often search finds the page that holds the answer.

Run with: python eval_search.py
"""

import rag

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
    print(f"Settings: chunk size {rag.CHUNK_SIZE}, overlap {rag.CHUNK_OVERLAP}, "
          f"top {rag.TOP_K}, {collection.count()} chunks\n")

    hits = 0
    for question, expected in TESTS:
        found = [c["page"] for c in rag.search(collection, question)]
        hit = any(page in found for page in expected)
        hits += hit
        print(f"{'HIT ' if hit else 'MISS'} | want {expected} | got {found} | {question}")

    print(f"\nSearch hit rate: {hits}/{len(TESTS)} = {hits / len(TESTS):.0%}")


if __name__ == "__main__":
    main()