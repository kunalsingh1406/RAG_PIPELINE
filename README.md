# Food-Delivery Support RAG

A retrieval-augmented generation (RAG) assistant that answers customer-support questions for a food-delivery platform (refunds, cancellations, delivery delays, membership and more) using only the policy documents it's given. It cites its sources and refuses when the documents don't contain the answer.

> **Status:** Phase 1 of 6 complete (core pipeline restructured). The support documents and a real evaluation suite are in progress. See [Roadmap](#roadmap).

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
| Chunking | Recursive splitter, 1000 chars / 200 overlap | Splits on paragraph, then line, then word boundaries; overlap keeps sentences that cross a boundary |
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
uv run python main.py ingest                 # index everything under data/
uv run python main.py ingest --reset         # rebuild the index from scratch
uv run python main.py ask "What is multi-head attention?"
```

Example output:

```
Multi-Head Attention linearly projects the queries, keys and values h times ... [1][2][4]

Sources:
  [1] attention.pdf (page 5)  score=0.571
  [2] attention.pdf (page 4)  score=0.561
```

An off-topic question ("How do I get a refund for a late pizza delivery?" against the current corpus) returns the refusal, with top scores around 0.03.

## Project structure

```
main.py              CLI
src/rag/             config, loader, chunker, embeddings, vector_store, retriever, generator, pipeline
src/evaluation.py    legacy evaluator (being replaced in Phases 3–5)
data/                source documents; data/vector_store/ holds the generated index
notebook/            original exploratory notebooks
```

## Roadmap

- [x] **Phase 1:** modular pipeline, cosine scoring, idempotent ingestion, grounded prompt
- [ ] **Phase 2:** food-delivery support document set
- [ ] **Phase 3:** labelled evaluation set (questions mapped to the chunks that answer them, plus unanswerable questions)
- [ ] **Phase 4:** retrieval metrics: Recall@k, MRR, nDCG
- [ ] **Phase 5:** answer metrics: faithfulness, relevance, refusal accuracy
- [ ] **Phase 6:** experiments: chunk size, hybrid BM25 + vector search, reranking

## Results

No metrics reported yet. Numbers will be added here once they've been measured against the labelled test set (Phase 4 onwards).
