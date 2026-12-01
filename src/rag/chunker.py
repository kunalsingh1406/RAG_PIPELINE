"""
Chunking: splits documents into pieces small enough to embed well.

Markdown files are split on their headings first, so each chunk is one section
(one rule). Anything still longer than chunk_size is split by characters.
"""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .config import settings

HEADERS = [("#", "title"), ("##", "section")]


def _split_markdown(doc: Document) -> List[Document]:
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=True)
    return [
        Document(page_content=section.page_content, metadata={**doc.metadata, **section.metadata})
        for section in splitter.split_text(doc.page_content)
    ]


def split_documents(
    documents: List[Document],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> List[Document]:
    sections = []
    for doc in documents:
        sections.extend(_split_markdown(doc) if doc.metadata.get("file_type") == "md" else [doc])

    # Try paragraph -> line -> word boundaries in that order
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(sections)

    counters = {}
    for chunk in chunks:
        # Prefix the heading path so a chunk that never says "refund" still embeds as part of the refund policy
        heading = " > ".join(chunk.metadata[k] for k in ("title", "section") if k in chunk.metadata)
        if heading:
            chunk.page_content = f"{heading}\n{chunk.page_content}"

        # Position of each chunk within its source file, useful for citations and debugging
        source = chunk.metadata["source_file"]
        chunk.metadata["chunk_index"] = counters.get(source, 0)
        counters[source] = chunk.metadata["chunk_index"] + 1

    print(f"Split {len(documents)} documents into {len(sections)} sections and {len(chunks)} chunks")
    return chunks
