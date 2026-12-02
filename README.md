# Food-Delivery Support RAG

A retrieval-augmented generation (RAG) assistant that answers customer-support questions for a food-delivery platform (refunds, cancellations, delivery delays, membership and more) using only the policy documents it's given. It cites its sources and refuses when the documents don't contain the answer.

> **Status:** Phase 4 of 6 complete (pipeline, support documents, labelled test set, retrieval baseline). Answer-quality metrics are next. See [Roadmap](#roadmap).

## How it works

```
OFFLINE: ingest                                 ONLINE: ask
documents ─► load ─► chunk ─► embed ─┐          question ─► embed ─┐
                                     ▼                             ▼
                              ChromaDB (cosine) ◄──── top-k nearest chunks
                                                                   │
                                     grounded prompt + numbered context
                                                                   ▼
                                               LLM ─► answer with [n] citations
                                                      or "I don't have enough information…"
```

| Component | Choice | Why |
|---|---|---|
| Corpus | 8 policy docs, 55 sections (refunds, cancellations, delivery, membership, payments, food safety, orders/account, restaurant partners) | One rule per section with concrete numbers, so answers are checkable |
| Chunking | Split on Markdown headings, then recursive splitter (1000 chars / 200 overlap) for long sections | Each chunk is one complete rule; long text still breaks at paragraph/line/word boundaries |
| Chunk headers | Each chunk is prefixed with `Title > Section` | A section that never says "refund" still embeds as part of the refund policy |
| Embeddings | `all-MiniLM-L6-v2` (384-dim, normalized) | Small, fast, runs locally on CPU |
| Vector store | ChromaDB, cosine distance | Persistent and embedded; scores are real cosine similarities |
| Chunk IDs | `sha256(source + content)` | Re-ingesting is idempotent, with no duplicate chunks |
| LLM | Groq `openai/gpt-oss-120b`, temperature 0.1 | Fast inference; model name is a single setting |
| Prompt | Answer only from context, cite, otherwise use a fixed refusal | Limits hallucination; refusals are easy to detect in evaluation |

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
echo "GROQ_API_KEY=your_key_here" > .env
```

## Usage

```bash
uv run python main.py ingest                 # index everything under data/docs/
uv run python main.py ingest --reset         # rebuild the index from scratch
uv run python main.py ask "does Plus membership remove the rain fee?"
uv run python -m src.eval.retrieval --name baseline   # retrieval metrics on the test set
```

Example output:

```
No. Plus members still pay the rain fee; free delivery only covers the standard
delivery fee, and surge, rain, small-order, and long-distance fees remain charged [1].

Sources:
  [1] plus_membership.md › Free delivery benefit  score=0.624
  [2] plus_membership.md › Cancelling Plus and refunds  score=0.593
```

Questions the documents don't cover ("can I order biryani for a party of 20?") get the refusal instead of a guess.

### Known failure (baseline)
Asked the way customers talk, "my food came 30 mins late, what do I get?" ranks the *Late delivery compensation* section 9th, so the bot refuses. Asked as "what compensation do I get for a late delivery?", it ranks 1st. This vocabulary mismatch is what the Phase 6 experiments target.

## Project structure

```
main.py              CLI
src/rag/             config, loader, chunker, embeddings, vector_store, retriever, generator, pipeline
src/eval/            evaluation: dataset validation, retrieval metrics (answer metrics in Phase 5)
src/evaluation.py    legacy evaluator (being replaced)
data/docs/           the support-policy corpus, one folder per category
data/eval/           labelled test set and saved results
data/vector_store/   the generated index
notebook/            original exploratory notebooks
```

## Roadmap

- [x] **Phase 1:** modular pipeline, cosine scoring, idempotent ingestion, grounded prompt
- [x] **Phase 2:** food-delivery support document set, heading-aware chunking
- [x] **Phase 3:** labelled evaluation set: 52 questions mapped to the sections that answer them, plus unanswerable questions
- [x] **Phase 4:** retrieval metrics: Recall@k, MRR, nDCG, plus a baseline
- [ ] **Phase 5:** answer metrics: faithfulness, relevance, refusal accuracy
- [ ] **Phase 6:** experiments: chunk size, hybrid BM25 + vector search, reranking

## Evaluation set

52 hand-labelled questions in `data/eval/test_set.jsonl`, each mapped to the policy section(s) that answer it:

| Type | Count | Example |
|---|---|---|
| direct | 11 | "How long does a refund to UPI take?" |
| colloquial | 13 | "they forgot my coke in the bag" |
| hinglish | 5 | "order late aaya, kuch milega kya?" |
| typo | 4 | "refnd for misssing item" |
| multi_section | 3 | "Plus member, 2 km away, ₹120 order: what fees?" |
| trick | 5 | "Does Plus membership waive the rain fee?" (no) |
| partner | 4 | "When do restaurants get paid?" |
| unanswerable | 7 | "Where is my order #48213 right now?" (should refuse) |

Labels reference sections rather than chunk IDs, so they stay valid across chunking experiments. `python -m src.eval.dataset` checks every label against the corpus.

## Results

### Retrieval baseline
`all-MiniLM-L6-v2`, heading-based chunks, 45 answerable questions. Scored at the section level.

| k | Hit@k | Recall@k | nDCG@k |
|---|---|---|---|
| 1 | 0.822 | 0.800 | 0.822 |
| 3 | 0.933 | 0.911 | 0.877 |
| 5 | 0.956 | 0.944 | 0.891 |
| 10 | 1.000 | 0.989 | 0.905 |

**MRR 0.881.** By type, Recall@1 is 0.909 for direct questions but **0.615 for colloquial** ones, and Recall@5 for Hinglish is 0.800. The system works best when customers phrase things like the policy does.

**Caveats:** the questions were written by the documents' author (scores are likely optimistic), and with n=45 one question is worth about 2 points of recall.

### Why there's no similarity cutoff
A sweep over `min_score` found no value that separates answerable from unanswerable questions. "Found a hair in my biryani" (should answer) scores 0.125, "best biryani near me" (should refuse) scores 0.127, and "refund policy for grocery orders" (should refuse) scores 0.706. Cosine similarity measures topic closeness, not whether the answer is present, so refusals are left to the grounded prompt and measured in Phase 5.
