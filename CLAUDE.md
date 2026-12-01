# CLAUDE.md

Guidance for Claude Code (and other AI coding agents) working in this repository.

## Project

A RAG (retrieval-augmented generation) support assistant for a food-delivery use case: it answers customer questions from policy documents and refuses when the documents don't cover the question. It's an interview-prep portfolio project, so **correctness of the metrics matters more than features**. Never report a number that wasn't measured against labelled data.

## Commands

```bash
uv sync                                   # install deps into .venv
uv run python main.py ingest              # load -> chunk -> embed -> upsert into Chroma
uv run python main.py ingest --reset      # drop the collection first
uv run python main.py ask "question"      # retrieve + generate, prints answer and sources
uv add <package>                          # add a dependency (updates pyproject.toml + uv.lock)
```

`GROQ_API_KEY` must be set in `.env` (gitignored) for `ask`. `ingest` and retrieval don't need it.

## Architecture

```
src/rag/
  config.py        Settings dataclass: the single source of truth for paths, models, chunking, top_k
  loader.py        files -> LangChain Documents; adds source_file, file_type, category (= parent folder)
  chunker.py       .md split on #/## headings first, then RecursiveCharacterTextSplitter for long sections;
                   prepends "Title > Section" to each chunk; adds title, section, chunk_index metadata
  embeddings.py    SentenceTransformer, normalize_embeddings=True
  vector_store.py  Chroma, hnsw:space=cosine, ID = sha256(source_file::content)[:16]
  retriever.py     score = 1 - cosine distance; returns RetrievedChunk dataclasses
  generator.py     grounded system prompt + Groq LLM; fixed NO_ANSWER refusal string
  pipeline.py      RAGPipeline.ingest() / .ask(); Generator is created lazily
src/evaluation.py  LEGACY evaluator; its metrics are heuristic placeholders, being replaced (see Roadmap)
main.py            argparse CLI over RAGPipeline
notebook/          original exploratory notebooks; reference only, they use the old `pdf_documents` collection
data/docs/<category>/*.md   the corpus: 8 support policies, 55 sections (one rule per ## section)
data/pdf, data/text_files   legacy corpus (attention paper), no longer ingested
data/vector_store/          persisted Chroma DB (generated)
```

Flow: `ingest`: load -> split -> embed -> upsert. `ask`: embed query -> top-k cosine search -> prompt with numbered context -> LLM -> answer with [n] citations.

## Conventions

- Every tunable lives in `config.py`. Don't hardcode model names, paths or thresholds in modules.
- Ingestion must stay **idempotent**: content-hash IDs + upsert, and re-ingesting a file deletes its old chunks first.
- Scores are cosine similarities in [-1, 1]. Don't reintroduce `1/(1+distance)`; it maps unrelated text to ~0.33.
- The generator must answer only from context and return `NO_ANSWER` verbatim when it can't. Evaluation detects refusals by exact match.
- Match the existing style: module docstring, type hints, short comments explaining *why*, `print` for CLI progress (no logging framework yet).
- Import as `from src.rag import ...` from the project root.
- Corpus docs: one rule per `##` section, each section self-contained (no "these"/"above"), concrete numbers. The platform is fictional; no real company names, branding or terms. Run `ingest --reset` after editing docs.

## Gotchas

- **The project lives in an iCloud-synced Desktop.** `.venv` is a symlink to `.venv.nosync/` so iCloud doesn't offload it (offloaded files made imports hang). Never recreate a real `.venv` directory here. `.venv.old/` is the broken old env, safe to delete.
- **Groq retires models.** `llama-3.3-70b-versatile` returns 404 as of Dec 2026; the current model is `openai/gpt-oss-120b`. List available models with `Groq().models.list()`.
- The Chroma DB also contains the legacy `pdf_documents` collection (~215 duplicated chunks). The app uses `documents`.
- `data/vector_store/` is still tracked in git even though it's generated output.
- Known retrieval failure (the baseline to beat in Phase 6): "my food came 30 mins late, what do I get?" ranks `refund_policy.md › Late delivery compensation` 9th (vocabulary mismatch), so the bot refuses. "what compensation do I get for a late delivery?" ranks it 1st.

## Roadmap

| Phase | Status |
|---|---|
| 0. Concept refresher | Done |
| 1. Restructure into `src/rag/`, cosine scores, idempotent ingest, grounded prompt | Done |
| 2. Food-delivery support docs + heading-aware chunking | Done |
| 3. Labelled test set: questions -> gold chunk IDs, plus unanswerable questions | Next |
| 4. Retrieval metrics: Recall@k, MRR, nDCG; pick `min_score` from data | |
| 5. Generation metrics: faithfulness, answer relevance, refusal accuracy (LLM-as-judge) | |
| 6. Experiments: chunk size, hybrid BM25 + vector, reranker, with a before/after results table | |

## Working with the user

The user is rebuilding this project to prepare for a Zomato interview and wants to learn along the way. For each phase: briefly explain the concepts, build in small steps, then list interview-style questions at the end without waiting for answers. Use food-delivery examples. Write generic policies; don't copy Zomato's branding or real terms. Update this file and `README.md` at the end of every phase.
