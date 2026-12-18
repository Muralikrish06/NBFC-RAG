"""The documents a user can chat with: adding, searching, reading, deleting.

Only the server uses this class. Chroma must not be changed by two programs at
the same time, so the chat screen sends its uploads to the server.
"""

import hashlib
import json
import logging
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, RLock

from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer

from .config import (CHROMA_DIR, EMBEDDING_MODEL, KYC, LIBRARY_DIR, PARAGRAPHS_PATH,
                     RERANK_CANDIDATES, SAMPLES_DIR)
from .general import UnreadablePdf, read_pages, split_pages
from .index import Hit, Searcher, open_chroma, remove_document, rerank

log = logging.getLogger(__name__)
EMBED_BATCH = 16  # small, so that questions can be answered in between


class Library:
    def __init__(self, embeddings: HuggingFaceEmbeddings, folder: Path = LIBRARY_DIR,
                 chroma_folder: Path = CHROMA_DIR, reranker: CrossEncoder | None = None) -> None:
        self.reranker = reranker
        self.rerank_lock = Lock()  # one at a time, but an upload can go on meanwhile
        self.folder = folder
        self.store = open_chroma(embeddings, chroma_folder)
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL, local_files_only=True)
        self.lock = RLock()  # one thread at a time uses the model and the index
        self.worker = ThreadPoolExecutor(max_workers=1)  # PyMuPDF is not thread-safe
        self.jobs: dict[str, dict] = {}  # documents being prepared, or that failed
        self.searchers: dict[str, Searcher] = {}
        folder.mkdir(parents=True, exist_ok=True)
        self._clean_up()

    def _clean_up(self) -> None:
        """Remove what an interrupted upload left behind."""
        for item in self.folder.iterdir():
            if item.is_dir() and not (item / "info.json").exists():
                shutil.rmtree(item)
        known = {d["document_id"] for d in self.documents()} | {KYC.document_id}
        stored = {m["document_id"] for m in self.store.get(include=["metadatas"])["metadatas"]}
        for document_id in stored - known:
            remove_document(self.store, document_id)

    # Listing

    def documents(self) -> list[dict]:
        found = []
        if PARAGRAPHS_PATH.exists():
            found.append({"document_id": KYC.document_id, "title": KYC.title, "pages": 96,
                          "kind": "rbi", "status": "ready", "warning": ""})
        saved = [json.loads(p.read_text(encoding="utf-8"))
                 for p in self.folder.glob("*/info.json")]
        found += sorted(saved, key=lambda d: d["title"].lower())
        return found + [job for job in list(self.jobs.values())
                        if job["document_id"] not in {d["document_id"] for d in found}]

    def document(self, document_id: str) -> dict:
        for item in self.documents():
            if item["document_id"] == document_id:
                return item
        raise LookupError(f"Unknown document_id '{document_id}'")

    # Adding and deleting

    def add(self, data: bytes, filename: str) -> str:
        """Start preparing an uploaded PDF; returns its id at once."""
        digest = hashlib.sha256(data).hexdigest()
        if KYC.path.exists() and digest == hashlib.sha256(KYC.path.read_bytes()).hexdigest():
            return KYC.document_id
        title = " ".join(re.sub(r"[_\s]+", " ", Path(filename).stem).split())[:100] or "Document"
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "document"
        document_id = f"{slug}-{digest[:10]}"
        with self.lock:
            # The same file under another name is still the same document.
            for item in self.documents():
                if item["document_id"].endswith(digest[:10]) and item["status"] != "failed":
                    return item["document_id"]
            self.jobs[document_id] = {
                "document_id": document_id, "title": title, "kind": "general",
                "status": "processing", "stage": "Waiting", "progress": 0.0, "warning": ""}
        self.worker.submit(self._prepare, document_id, title, data)
        return document_id

    def _prepare(self, document_id: str, title: str, data: bytes) -> None:
        job, folder = self.jobs[document_id], self.folder / document_id

        def report(stage: str, progress: float) -> None:
            job.update(stage=stage, progress=round(progress, 3))

        try:
            folder.mkdir(exist_ok=True)
            path = folder / "document.pdf"
            path.write_bytes(data)
            report("Reading the pages", 0)
            pages = read_pages(path, lambda done: report("Reading the pages", done * 0.4))
            report("Splitting the text", 0.4)
            chunks = split_pages(pages, document_id, title, self.tokenizer)
            for start in range(0, len(chunks), EMBED_BATCH):
                batch = chunks[start:start + EMBED_BATCH]
                with self.lock:
                    self.store.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])
                report("Learning the content", 0.4 + 0.6 * (start + len(batch)) / len(chunks))
            (folder / "pages.json").write_text(json.dumps(pages, ensure_ascii=False),
                                               encoding="utf-8")
            info = {"document_id": document_id, "title": title, "pages": len(pages),
                    "chunks": len(chunks), "kind": "general", "status": "ready",
                    "warning": warning(pages)}
            # Written last: a document counts as ready only when this file exists.
            (folder / "info.json").write_text(json.dumps(info, ensure_ascii=False),
                                              encoding="utf-8")
            self.jobs.pop(document_id, None)
        except Exception as error:
            if not isinstance(error, UnreadablePdf):
                log.exception("Could not prepare %s", document_id)
            with self.lock:
                remove_document(self.store, document_id)
            shutil.rmtree(folder, ignore_errors=True)
            message = (str(error) if isinstance(error, UnreadablePdf)
                       else "Something went wrong while preparing this PDF.")
            job.update(status="failed", error=message)

    def delete(self, document_id: str) -> None:
        item = self.document(document_id)
        if item["kind"] == "rbi":
            raise ValueError("The built-in document cannot be deleted.")
        if item["status"] == "processing":
            raise ValueError("Wait until the document is ready before deleting it.")
        with self.lock:
            self.jobs.pop(document_id, None)
            self.searchers.pop(document_id, None)
            remove_document(self.store, document_id)
            shutil.rmtree(self.folder / document_id, ignore_errors=True)
            (SAMPLES_DIR / f"{document_id}.json").unlink(missing_ok=True)

    # Using a document

    def searcher(self, document_id: str) -> Searcher:
        if self.document(document_id)["status"] != "ready":
            raise LookupError(f"Document '{document_id}' is not ready")
        with self.lock:
            if document_id not in self.searchers:
                self.searchers[document_id] = Searcher(self.store, document_id)
            return self.searchers[document_id]

    def search(self, document_id: str, question: str, k: int, **filters: str) -> list[Hit]:
        with self.lock:
            wanted = max(k, RERANK_CANDIDATES) if self.reranker else k
            hits = self.searcher(document_id).search(question, k=wanted, **filters)
        if self.reranker:
            with self.rerank_lock:
                hits = rerank(self.reranker, question, hits)
        return hits[:k]

    def page(self, document_id: str, number: int) -> str:
        path = self.folder / self.document(document_id)["document_id"] / "pages.json"
        if not path.exists():
            raise LookupError("This document is read by paragraph, not by page.")
        pages = json.loads(path.read_text(encoding="utf-8"))
        if not 1 <= number <= len(pages):
            raise LookupError(f"This document has pages 1 to {len(pages)}.")
        return pages[number - 1]

    def typical_passages(self, document_id: str, count: int) -> list[dict]:
        """Passages from all over the document, for writing sample questions."""
        documents = list(self.searcher(document_id).documents.values())
        documents.sort(key=lambda d: (d.metadata["part"] != "Directions", d.metadata["page_start"]))
        size = max(1, len(documents) / count)
        chosen = []
        for i in range(min(count, len(documents))):
            group = documents[int(i * size):max(int((i + 1) * size), int(i * size) + 1)]
            best = max(group, key=lambda d: prose(d.page_content))
            if prose(best.page_content) > 0:
                chosen.append({"citation": best.metadata["citation"], "text": best.page_content})
        return chosen


def prose(text: str) -> float:
    """Higher for full sentences, zero for contents pages, tables and references."""
    if re.search(r"\.{4,}|(?:\. ){4,}", text) or text.count("|") > 8 or text.count("[") > 5:
        return 0
    sentences = re.findall(r"[A-Z][^.!?]{40,300}[.!?](?:\s|$)", text)
    words = re.findall(r"[A-Za-z]{3,}", text)
    return len(sentences) * len(words) / (1 + len(re.findall(r"\d{4}", text)))


def warning(pages: list[str]) -> str:
    notes = []
    empty = [n for n, page in enumerate(pages, start=1) if len(page) < 20]
    if empty:
        shown = ", ".join(map(str, empty[:8])) + ("..." if len(empty) > 8 else "")
        notes.append(f"No text was found on {len(empty)} of {len(pages)} pages ({shown}).")
    letters = re.findall(r"[^\W\d_]", "".join(pages))
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.7:
        notes.append("This document does not seem to be in English, so answers may be poor.")
    return " ".join(notes)
