"""
Embeddings: turns text into normalized vectors.
"""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as hf_logging

from .config import settings

# Hide per-weight loading bars and load reports; real errors still show
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


class EmbeddingModel:
    def __init__(self, model_name: str = settings.embedding_model):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        # Normalized vectors make cosine similarity equal to a plain dot product
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([text], normalize_embeddings=True)[0]
