"""
Central configuration for the RAG system.
Every tunable value lives here so experiments change one place, not five.
"""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    # Paths
    data_dir: Path = PROJECT_ROOT / "data" / "docs"
    persist_dir: Path = PROJECT_ROOT / "data" / "vector_store"
    collection_name: str = "documents"

    # Ingestion
    file_types: tuple = (".pdf", ".txt", ".md")
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"

    # Retrieval
    top_k: int = 5
    min_score: float = 0.0  # cosine similarity, range [-1, 1]

    # Generation
    llm_model: str = "openai/gpt-oss-120b"
    temperature: float = 0.1
    max_tokens: int = 1024

    # Folders under data_dir that are never ingested
    exclude_dirs: tuple = field(default_factory=lambda: ("vector_store",))


settings = Settings()
