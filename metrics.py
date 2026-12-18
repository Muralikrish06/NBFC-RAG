"""Retrieval metrics.

Each question lists its evidence: the pieces of text needed to answer it. A
retrieved chunk is relevant if it contains at least one piece.
"""

import re

from langchain_core.documents import Document


def squash(text: str) -> str:
    return re.sub(r"[\W_]", "", text).lower()


def evidence_in(document: Document, evidence: list[dict]) -> set[int]:
    """Which pieces of evidence this chunk contains."""
    data, text = document.metadata, squash(document.page_content)
    return {i for i, e in enumerate(evidence)
            if (data["part"], data["paragraph"]) == (e["part"], e["paragraph"])
            and squash(e["text"]) in text}


def score(found: list[set[int]], evidence_count: int, relevant_count: int,
          k: int) -> dict[str, float]:
    """Metrics for one question. found = evidence in each result, best first.

    hit: 1 if any piece was found; recall: share of the pieces found;
    precision: share of the k results that are relevant; best_precision: the
    highest precision possible, as few chunks are relevant; context_precision:
    1 if the relevant results come before the others; mrr: 1 / rank of the
    first relevant result.
    """
    top = found[:k]
    relevant = [bool(pieces) for pieces in top]
    at_hits = [sum(relevant[:i]) / i for i, yes in enumerate(relevant, start=1) if yes]
    return {
        "hit": float(any(relevant)),
        "recall": len(set().union(*top)) / evidence_count,
        "precision": sum(relevant) / k,
        "best_precision": min(relevant_count, k) / k,
        "context_precision": sum(at_hits) / len(at_hits) if at_hits else 0.0,
        "mrr": 1 / (relevant.index(True) + 1) if any(relevant) else 0.0,
    }
