"""Ask every test question and check the answers automatically.

Run with: python eval_answers.py > answer_results.txt
It is slow: the model answers 25 questions.
"""

import sys
import time

import rag
from eval_search import has_evidence
from test_set import TESTS

# Answers can contain symbols like ₹ or –. Without this, Windows fails to
# write them to a file.
sys.stdout.reconfigure(encoding="utf-8")


def grade(test, reply, chunks):
    """Return a list of problems with one answer. An empty list means PASS."""
    refused = rag.NOT_FOUND in reply
    if not test["pages"]:
        return [] if refused else ["should have said it couldn't find this"]
    if refused:
        return ["refused, but the policy does answer this"]

    problems = []
    lowered = reply.lower()
    for alternatives in test["facts"]:
        if not any(a.lower() in lowered for a in alternatives):
            problems.append(f"missing fact: one of {alternatives}")
    problems += rag.check_citations(reply, chunks)

    # A chunk labelled "Pages 15-16" could hold the answer on either page,
    # so citing any page of a chunk that covers a correct page counts.
    allowed = set(test["pages"])
    for chunk in chunks:
        if rag.chunk_pages(chunk) & set(test["pages"]):
            allowed |= rag.chunk_pages(chunk)
    if not rag.cited_pages(reply) & allowed:
        problems.append(f"does not cite the page with the answer {test['pages']}")
    return problems


def main():
    pages = rag.remove_headers(rag.read_pdf("data/policy.pdf"))
    collection = rag.build_index(rag.make_chunks(pages))
    print(f"Settings: model {rag.LLM_MODEL}, embedding {rag.EMBED_MODEL or 'MiniLM'}, "
          f"chunking by {rag.CHUNKING}, top {rag.TOP_K}\n")

    passed, seconds = 0, []
    search_misses = 0  # failures where search never found the answer
    for number, test in enumerate(TESTS, start=1):
        start = time.perf_counter()
        reply, chunks = rag.answer(collection, test["question"])
        seconds.append(time.perf_counter() - start)

        problems = grade(test, reply, chunks)
        passed += not problems
        found = any(has_evidence(c, test["evidence"]) for c in chunks)
        if problems and test["evidence"] and not found:
            search_misses += 1
        print(f"{number}. {'PASS' if not problems else 'FAIL'} | {seconds[-1]:.0f}s | {test['question']}")
        print(f"   Searched: {[rag.page_label(c) for c in chunks]}")
        if test["evidence"]:
            print(f"   Answer text retrieved: {'yes' if found else 'NO'}")
        print(f"   Answer: {' '.join(reply.split())}")
        for problem in problems:
            print(f"   Problem: {problem}")
        print()
        print(f"{number}/{len(TESTS)} done", file=sys.stderr)  # progress on screen

    failed = len(TESTS) - passed
    print(f"Passed: {passed}/{len(TESTS)} = {passed / len(TESTS):.0%}")
    print(f"Failures caused by search (answer text not retrieved): {search_misses}/{failed}")
    print(f"Failures caused by the model (answer text was retrieved): {failed - search_misses}/{failed}")
    print(f"Average time per answer: {sum(seconds) / len(seconds):.1f}s")


if __name__ == "__main__":
    main()