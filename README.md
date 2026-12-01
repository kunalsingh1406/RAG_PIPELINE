# Food-Delivery Support RAG

A retrieval-augmented generation (RAG) assistant that answers customer-support questions for a food-delivery platform (refunds, cancellations, delivery delays, membership and more) using only the policy documents it's given. It cites its sources and refuses when the documents don't contain the answer.

> **Status:** Phase 2 of 6 complete (pipeline + support document set). A real evaluation suite is in progress. See [Roadmap](#roadmap).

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
src/evaluation.py    legacy evaluator (being replaced in Phases 3–5)
data/docs/           the support-policy corpus, one folder per category
data/vector_store/   the generated index
notebook/            original exploratory notebooks
```

## Roadmap

- [x] **Phase 1:** modular pipeline, cosine scoring, idempotent ingestion, grounded prompt
- [x] **Phase 2:** food-delivery support document set, heading-aware chunking
- [ ] **Phase 3:** labelled evaluation set (questions mapped to the chunks that answer them, plus unanswerable questions)
- [ ] **Phase 4:** retrieval metrics: Recall@k, MRR, nDCG
- [ ] **Phase 5:** answer metrics: faithfulness, relevance, refusal accuracy
- [ ] **Phase 6:** experiments: chunk size, hybrid BM25 + vector search, reranking

## Results

No metrics reported yet. Numbers will be added here once they've been measured against the labelled test set (Phase 4 onwards).
