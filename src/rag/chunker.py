"""
Chunking: splits documents into overlapping pieces small enough to embed well.
"""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings


def split_documents(
    documents: List[Document],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> List[Document]:
    """Split documents, trying paragraph -> line -> word boundaries in that order."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # Position of each chunk within its source file, useful for citations and debugging
    counters = {}
    for chunk in chunks:
        source = chunk.metadata["source_file"]
        chunk.metadata["chunk_index"] = counters.get(source, 0)
        counters[source] = chunk.metadata["chunk_index"] + 1

    print(f"Split {len(documents)} pages into {len(chunks)} chunks")
    return chunks
