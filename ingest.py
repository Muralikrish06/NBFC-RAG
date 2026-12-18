"""Build the index of the built-in RBI document. Uploaded PDFs: see library.py.

Run: uv run python -m nbfc_rag.ingest
"""

import json
import re
import socket
import sys
import time
from collections import Counter

from transformers import AutoTokenizer

from .config import (EMBEDDING_MODEL, INDEX_DIR, KYC, MODEL_MAX_TOKENS, PARAGRAPHS_PATH,
                     SERVER_PORT, Source)
from .index import load_embeddings, load_reranker, open_chroma, replace_document
from .split import Paragraph, as_record, load_paragraphs, load_text, split_paragraphs


def lost_characters(source: Source, paragraphs: list[Paragraph]) -> int:
    """Letters and digits in the PDF that are missing after splitting."""
    def letters(*texts: str) -> Counter:
        return Counter(re.sub(r"[\W_]|", "", "".join(texts)))

    text, footnotes = load_text(source)
    headings = {(p.part, p.chapter) for p in paragraphs}
    sections = {(p.chapter, p.section) for p in paragraphs}
    kept = letters(
        *(p.text for p in paragraphs),
        *(p.number for p in paragraphs if p.number[0].isdigit()),
        *(part + chapter for part, chapter in headings),
        *(section for _, section in sections),
        "To" * sum(p.number == "Distribution list" for p in paragraphs))
    return sum((letters(text, *footnotes.values()) - kept).values())


def check(source: Source, paragraphs: list[Paragraph]) -> None:
    found = [p.number for p in paragraphs if p.part == "Directions" and p.number.isdigit()]
    if found != [str(n) for n in range(1, source.last_paragraph + 1)]:
        raise ValueError(f"Expected paragraphs 1-{source.last_paragraph}, got {found}")
    if lost := lost_characters(source, paragraphs):
        raise ValueError(f"{lost} characters of {source.path.name} were lost")


def main() -> None:
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", SERVER_PORT)) == 0:
            sys.exit("Stop the application first; it is using the index.")
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    load_reranker()  # downloads it once; the server works offline
    paragraphs = load_paragraphs(KYC)
    check(KYC, paragraphs)
    chunks = split_paragraphs(KYC, paragraphs, tokenizer)
    sizes = sorted(len(tokenizer.encode(c.page_content, verbose=False)) for c in chunks)
    if sizes[-1] > MODEL_MAX_TOKENS:
        raise ValueError(f"A chunk has {sizes[-1]} tokens; the limit is {MODEL_MAX_TOKENS}")
    print(f"{KYC.document_id}: {len(paragraphs)} paragraphs, {len(chunks)} chunks "
          f"(tokens: median {sizes[len(sizes) // 2]}, max {sizes[-1]})")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    stored = replace_document(open_chroma(load_embeddings()), KYC.document_id, chunks)
    if stored != len(chunks):
        raise ValueError(f"Stored {stored} of {len(chunks)} chunks")
    PARAGRAPHS_PATH.write_text(
        json.dumps([as_record(p) for p in paragraphs], ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"Stored {stored} chunks in {INDEX_DIR} ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
