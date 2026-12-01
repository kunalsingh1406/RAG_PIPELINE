"""
Evaluation dataset: loads the labelled test set and checks it against the corpus.

Labels point at sections ("refund_policy.md#Late delivery compensation"), not chunk
IDs, so they stay valid when chunking changes.
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

from src.rag.config import PROJECT_ROOT, settings
from src.rag.loader import load_documents
from src.rag.chunker import split_documents

TEST_SET_PATH = PROJECT_ROOT / "data" / "eval" / "test_set.jsonl"


@dataclass
class TestCase:
    id: str
    type: str
    question: str
    relevant: List[str]
    reference_answer: Optional[str]

    @property
    def answerable(self) -> bool:
        return bool(self.relevant)


def section_key(metadata: dict) -> str:
    """The label a chunk matches against: '<source_file>#<section>'."""
    return f"{metadata.get('source_file')}#{metadata.get('section')}"


def load_test_set(path: Path = TEST_SET_PATH) -> List[TestCase]:
    with open(path, encoding="utf-8") as f:
        return [TestCase(**json.loads(line)) for line in f if line.strip()]


def corpus_sections() -> Set[str]:
    chunks = split_documents(load_documents(settings.data_dir))
    return {section_key(c.metadata) for c in chunks}


def validate(cases: List[TestCase]) -> List[str]:
    """Return a list of problems; empty means the test set is consistent with the corpus."""
    problems = []
    ids = Counter(c.id for c in cases)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]

    sections = corpus_sections()
    for case in cases:
        for label in case.relevant:
            if label not in sections:
                problems.append(f"{case.id}: label not found in corpus: {label}")
        if case.answerable and not case.reference_answer:
            problems.append(f"{case.id}: answerable but has no reference_answer")
    return problems


if __name__ == "__main__":
    cases = load_test_set()
    problems = validate(cases)
    print(f"\n{len(cases)} test cases")
    for t, n in sorted(Counter(c.type for c in cases).items()):
        print(f"  {t:<14} {n}")
    covered = {label for c in cases for label in c.relevant}
    print(f"Sections covered: {len(covered)} of {len(corpus_sections())}")
    print("\nOK" if not problems else "\n".join(["PROBLEMS:"] + problems))
