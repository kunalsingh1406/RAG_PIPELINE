"""
Retrieval: finds the chunks most similar to a question.
"""

from dataclasses import dataclass
from typing import Any, Dict, List

from .config import settings
from .embeddings import EmbeddingModel
from .vector_store import VectorStore


@dataclass
class RetrievedChunk:
    id: str
    content: str
    metadata: Dict[str, Any]
    score: float  # cosine similarity, higher = more similar
    rank: int

    @property
    def citation(self) -> str:
        source = self.metadata.get("source_file", "unknown")
        if "section" in self.metadata:
            return f"{source} › {self.metadata['section']}"
        page = self.metadata.get("page")
        return f"{source} (page {page + 1})" if isinstance(page, int) else source


class Retriever:
    def __init__(self, vector_store: VectorStore, embedder: EmbeddingModel):
        self.vector_store = vector_store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = settings.top_k, min_score: float = settings.min_score) -> List[RetrievedChunk]:
        results = self.vector_store.query(self.embedder.embed_query(query), top_k)

        chunks = []
        for rank, (cid, content, metadata, distance) in enumerate(
            zip(results["ids"], results["documents"], results["metadatas"], results["distances"]), start=1
        ):
            # Cosine collection: distance = 1 - cosine_similarity
            score = 1.0 - distance
            if score >= min_score:
                chunks.append(RetrievedChunk(cid, content, metadata, score, rank))
        return chunks
