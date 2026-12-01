"""
Vector store: persists chunks + embeddings in ChromaDB.

Two fixes over the notebook version:
- The collection uses cosine distance, so 1 - distance is a real cosine similarity.
- Chunk IDs are content hashes, so re-ingesting never creates duplicates.
"""

import hashlib
from typing import Any, Dict, List

import chromadb
import numpy as np
from langchain_core.documents import Document

from .config import settings


def chunk_id(chunk: Document) -> str:
    """Same source + same text -> same ID, no matter how many times we ingest."""
    key = f"{chunk.metadata['source_file']}::{chunk.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _clean_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    # Chroma only accepts str/int/float/bool values, and no empty strings are useful
    return {
        k: v for k, v in metadata.items()
        if isinstance(v, (str, int, float, bool)) and v != ""
    }


class VectorStore:
    def __init__(self, collection_name: str = settings.collection_name, persist_dir=settings.persist_dir):
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection_name = collection_name
        self.collection = self._get_collection()

    def _get_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def reset(self):
        """Drop and recreate the collection (only this collection, not others in the same DB)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self._get_collection()

    def upsert(self, chunks: List[Document], embeddings: np.ndarray):
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        # Re-ingesting a file replaces its old chunks, so edited text doesn't leave stale copies behind
        for source in {c.metadata["source_file"] for c in chunks}:
            self.collection.delete(where={"source_file": source})

        # Identical chunks within one batch would collide on ID; keep the first
        seen = set()
        ids, docs, metas, vectors = [], [], [], []
        for chunk, vector in zip(chunks, embeddings):
            cid = chunk_id(chunk)
            if cid in seen:
                continue
            seen.add(cid)
            ids.append(cid)
            docs.append(chunk.page_content)
            metas.append(_clean_metadata(chunk.metadata))
            vectors.append(vector.tolist())

        self.collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)
        print(f"Upserted {len(ids)} chunks (collection now holds {self.count()})")

    def query(self, embedding: np.ndarray, top_k: int) -> Dict[str, List]:
        results = self.collection.query(query_embeddings=[embedding.tolist()], n_results=top_k)
        # Chroma returns one list per query; we only ever send one
        return {key: results[key][0] for key in ("ids", "documents", "metadatas", "distances")}
