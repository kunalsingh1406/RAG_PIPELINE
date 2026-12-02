"""
Pipeline: wires the components into the two flows, ingest (offline) and ask (online).
"""

from dataclasses import dataclass
from typing import List, Optional

from .chunker import split_documents
from .config import settings
from .embeddings import EmbeddingModel
from .loader import load_documents
from .retriever import RetrievedChunk, Retriever
from .vector_store import VectorStore


@dataclass
class Answer:
    question: str
    answer: str
    sources: List[RetrievedChunk]


class RAGPipeline:
    def __init__(self):
        self.embedder = EmbeddingModel()
        self.vector_store = VectorStore()
        self.retriever = Retriever(self.vector_store, self.embedder)
        self._generator = None

    @property
    def generator(self):
        # Created on first use so ingest and retrieval-only evaluation don't need a Groq key
        if self._generator is None:
            from .generator import Generator
            self._generator = Generator()
        return self._generator

    def ingest(self, data_dir=settings.data_dir, reset: bool = False):
        if reset:
            self.vector_store.reset()
        documents = load_documents(data_dir)
        if not documents:
            print("Nothing to ingest")
            return
        chunks = split_documents(documents)
        embeddings = self.embedder.embed_documents([c.page_content for c in chunks])
        self.vector_store.upsert(chunks, embeddings)

    def ask(self, question: str, top_k: Optional[int] = None) -> Answer:
        chunks = self.retriever.retrieve(question, top_k=top_k or settings.top_k)
        return Answer(question, self.generator.generate(question, chunks), chunks)
