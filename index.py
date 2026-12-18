"""Build and search the index: Chroma for meaning, BM25 for exact words.

A cross-encoder then reads the question with each result and sorts them again.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import torch
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from .config import (CHROMA_DIR, COLLECTION, EMBEDDING_MODEL, KEYWORD_WEIGHT, MODEL_MAX_TOKENS,
                     QUERY_PROMPT, RERANK_THREADS, RERANKER_MODEL)

FILTERS = ("part", "chapter", "section", "paragraph")
STOPWORDS = set(
    "a an and any are as at be by can do does for from has have how i if in is it its may must "
    "of on or shall should such that the their there these they this to was what when where "
    "which who will with".split())
RRF_K = 60  # usual constant for merging two ranked lists


def tokenize(text: str) -> list[str]:
    """Keep "v-cip" whole and also index its parts."""
    tokens = []
    for word in re.findall(r"[a-z0-9]+(?:[-,.][a-z0-9]+)*", text.lower()):
        tokens.append(word)
        if "-" in word:
            tokens.extend(word.split("-"))
    return [t for t in tokens if t not in STOPWORDS]


def load_embeddings(offline: bool = False) -> HuggingFaceEmbeddings:
    """Load the model; offline uses the copy that ingestion already downloaded."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu", "local_files_only": offline},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": QUERY_PROMPT},
    )


def load_reranker(offline: bool = False) -> CrossEncoder:
    torch.set_num_threads(RERANK_THREADS)
    return CrossEncoder(RERANKER_MODEL, device="cpu", max_length=MODEL_MAX_TOKENS,
                        local_files_only=offline)


def open_chroma(embeddings: HuggingFaceEmbeddings, folder: Path = CHROMA_DIR) -> Chroma:
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(folder),
        collection_metadata={"hnsw:space": "cosine"},
        client_settings=Settings(anonymized_telemetry=False, is_persistent=True),
    )


def replace_document(store: Chroma, document_id: str, chunks: list[Document]) -> int:
    """Store a document's chunks; other documents are not touched."""
    remove_document(store, document_id)
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return len(store.get(where={"document_id": document_id}, include=[])["ids"])


def remove_document(store: Chroma, document_id: str) -> None:
    if ids := store.get(where={"document_id": document_id}, include=[])["ids"]:
        store.delete(ids=ids)


@dataclass
class Hit:
    document: Document
    score: float
    vector_rank: int | None
    keyword_rank: int | None


class Searcher:
    """Searches one document."""

    def __init__(self, store: Chroma, document_id: str) -> None:
        self.store, self.document_id = store, document_id
        saved = store.get(where={"document_id": document_id},
                          include=["documents", "metadatas"])
        if not saved["ids"]:
            raise LookupError(f"Document '{document_id}' has no index")
        self.ids = saved["ids"]
        self.documents = {
            i: Document(page_content=text, metadata=metadata)
            for i, text, metadata in zip(self.ids, saved["documents"], saved["metadatas"])}
        self.bm25 = BM25Okapi([tokenize(text) or [""] for text in saved["documents"]])

    def search(self, question: str, k: int = 5, pool: int = 20, **filters: str) -> list[Hit]:
        """Search by meaning and by words, e.g. search(q, part="Annex I")."""
        if unknown := set(filters) - set(FILTERS):
            raise ValueError(f"Unknown filter {sorted(unknown)}; use one of {FILTERS}")
        conditions = [{key: value} for key, value in
                      {"document_id": self.document_id, **filters}.items()]
        where = conditions[0] if len(conditions) == 1 else {"$and": conditions}

        found = self.store.similarity_search(question, k=pool, filter=where)
        vector = {d.metadata["chunk_id"]: rank for rank, d in enumerate(found, start=1)}

        scores = self.bm25.get_scores(tokenize(question))
        allowed = [
            (score, i) for score, i in zip(scores, self.ids)
            if score > 0 and all(self.documents[i].metadata[key] == value
                                 for key, value in filters.items())]
        best = sorted(allowed, key=lambda pair: -pair[0])[:pool]
        keyword = {i: rank for rank, (_, i) in enumerate(best, start=1)}

        hits = [
            Hit(self.documents[i],
                sum(weight / (RRF_K + ranks[i])
                    for ranks, weight in ((vector, 1.0), (keyword, KEYWORD_WEIGHT)) if i in ranks),
                vector.get(i), keyword.get(i))
            for i in vector.keys() | keyword.keys()]
        return sorted(hits, key=lambda h: (-h.score, h.document.metadata["chunk_id"]))[:k]


def rerank(model: CrossEncoder, question: str, hits: list[Hit]) -> list[Hit]:
    """Sort search results by how well the cross-encoder thinks they fit."""
    if not hits:
        return []
    # Small batches: less time is lost on filling up short texts.
    scores = model.predict([(question, h.document.page_content) for h in hits],
                           batch_size=4, show_progress_bar=False)
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    return [hits[i] for i in order]
