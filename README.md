# Health Insurance Policy Assistant

Ask plain-English questions about a health insurance policy PDF and get short answers
that cite the page they come from. Built with retrieval-augmented generation (RAG),
running fully on your own computer.

> For information only. Always confirm answers with your insurer.

![App screenshot](screenshot.png)

## Why

Policy wordings are long and legal. Waiting periods, limits and exclusions are easy to
miss. This app finds the clauses that answer a question and explains them simply,
without sending the document anywhere.

## How it works

```
PDF -> page text -> clause-based chunks -> embeddings (ChromaDB) -> search -> Llama 3.2 -> answer + page citations
```

1. **Extract** text page by page with pypdf, and remove the header repeated on every page.
2. **Chunk by clause.** The policy is split at numbered clauses ("10. Home Care Treatment")
   instead of fixed page pieces. Each chunk keeps the pages it covers.
3. **Label each chunk** with its part of the policy and clause, for example
   `[EXCLUSIONS > Sterility and Infertility]`, so the model knows whether a clause is a
   cover or an exclusion.
4. **Embed and search** with `nomic-embed-text` in ChromaDB. The 4 closest chunks are used.
5. **Answer** with Llama 3.2 (3B) through Ollama, at temperature 0 with a fixed seed so
   answers are repeatable. The prompt allows only the retrieved text and requires a page
   number for every fact.
6. **Check citations in code.** If the answer cites a page that was not retrieved, or
   none at all, the app shows a warning.

## Results

Tested on 25 questions about one policy (Star Comprehensive Insurance Policy), with answers
checked by hand: 23 the policy answers and 2 it doesn't (the app should refuse those).

| Change | Search: answer text in top 4 | Answers correct |
|---|---|---|
| Chunk by page, MiniLM embeddings (baseline) | 17/23 by page match | not measured |
| Chunk by clause, nomic-embed-text | 21/23 by page match | 18/25 |
| + section labels and prompt rules | 20/23 by exact phrase | 19–20/25 (varied between runs) |
| + fixed random seed (**final**) | **20/23** | **19/25 (76%)**, same in 3 runs |
| + question rewriting by the model (rejected) | 16/23 | 15/25 |

- An answer passes only if it states the key fact, cites a page that holds it, and cites no
  page that wasn't searched.
- Search is scored by whether a retrieved chunk contains the exact policy wording of the
  answer. Earlier rows were scored by page number, which is less strict.
- Average time per answer: about 0.6 seconds on the test machine.
- 25 questions is a small test set, so each question is worth 4%.
- Even at temperature 0, Ollama gave slightly different answers between runs, which moved
  the score between 19 and 20. Setting a fixed seed (`"seed": 42`) made three runs identical,
  so the final result is reproducible.

### What didn't work

Letting Llama 3.2 rewrite questions into policy wording before searching cut correct answers
from 20/25 to 15/25 in a test run. The 3B model changed what questions meant ("first 30 days" became "pre-existing
conditions") and added words that aren't in the policy. It is off by default
(`REWRITE_QUERIES = False` in `rag.py`).

### Known limitations

- Everyday words the policy never uses can be missed: "nose job" (the policy says cosmetic
  or plastic surgery) and "treated abroad" (territorial limit, India).
- When the model is unsure, it sometimes makes up an answer instead of refusing. For the
  delivery waiting period it said 30 days (the policy says 24 months), and in one run it
  gave 120 days for post-hospitalization (the policy says 90). The citation check catches
  wrong page numbers, but not wrong facts.
- Clause splitting looks for numbered clauses like "10. Home Care". It was designed on one
  insurer's policy and may need changes for others.
- Scanned PDFs (images of pages) have no text and are not supported.
- Tables lose their layout, so limits in tables can be matched to the wrong row.

## Run it yourself

Requirements: Python 3.10+, [Ollama](https://ollama.com), and about 3 GB of disk space.

```bash
ollama pull llama3.2
ollama pull nomic-embed-text

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux
pip install -r requirements.txt

streamlit run app.py
```

Then upload a policy PDF in the browser.

To run the tests, download the Star Comprehensive Insurance Policy wording from Star Health's
website, save it as `data/policy.pdf`, then run:

```bash
python eval_search.py
python eval_answers.py > answer_results.txt
```

## Files

| File | Purpose |
|---|---|
| `rag.py` | The pipeline: reading, chunking, embedding, search, answering, citation check |
| `app.py` | Streamlit web interface |
| `test_set.py` | The 25 test questions, answer pages, exact evidence phrases and key facts |
| `eval_search.py` | Measures where search ranks the text holding each answer |
| `eval_answers.py` | Asks every question and grades the answers |

## Design decisions

- **RAG instead of fine-tuning:** every policy is different, and a new PDF works without retraining.
- **Local models:** policy documents can contain personal details, so nothing leaves the computer.
- **Citation check in code, not only in the prompt:** a small model doesn't always follow
  instructions, so the app verifies page numbers itself.
- **Measure before changing:** every change was compared against the same test set, and
  changes that made results worse were rejected.

## Future work

- A larger answer model, which may fix the remaining reasoning mistakes
- Keyword search combined with embeddings, to catch exact terms
- Testing on policies from other insurers
- A hosted version for sharing
