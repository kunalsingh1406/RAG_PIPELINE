"""
Document loading: turns files on disk into LangChain Documents with metadata.
"""

from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document

from .config import settings


def _load_file(path: Path) -> List[Document]:
    if path.suffix == ".pdf":
        return PyMuPDFLoader(str(path)).load()
    return TextLoader(str(path), encoding="utf-8").load()


def load_documents(data_dir: Path = settings.data_dir) -> List[Document]:
    """Load every supported file under data_dir (recursively)."""
    data_dir = Path(data_dir)
    files = sorted(
        p for p in data_dir.rglob("*")
        if p.suffix in settings.file_types
        and not any(part in settings.exclude_dirs for part in p.relative_to(data_dir).parts)
    )
    print(f"Found {len(files)} files in {data_dir}")

    documents = []
    for path in files:
        try:
            docs = _load_file(path)
        except Exception as e:
            print(f"  ✗ {path.name}: {e}")
            continue

        for doc in docs:
            doc.metadata["source_file"] = path.name
            doc.metadata["file_type"] = path.suffix.lstrip(".")
            # Parent folder doubles as a category (e.g. data/docs/refunds/... -> "refunds")
            doc.metadata["category"] = path.parent.name
        documents.extend(docs)
        print(f"  ✓ {path.name}: {len(docs)} page(s)")

    print(f"Loaded {len(documents)} pages total")
    return documents
