"""Read and split any PDF.

The text is cut at headings and numbered clauses, so a chunk never mixes the
end of one with the start of the next. Long parts are then cut at paragraphs
and sentences, and each later piece repeats the opening words of its part.
"""

import re
from bisect import bisect_right
from collections.abc import Callable
from pathlib import Path

import pymupdf
import pymupdf4llm
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import PreTrainedTokenizerBase

from .config import CHUNK_TOKENS, MAX_PAGES

BATCH = 5  # pages read between two progress updates
HEADING = re.compile(r"^#{1,6} +(.+)$", re.MULTILINE)
SECTION_START = re.compile(r"\n\n(?=#{1,6} |(?:- )?\d{1,3}(?:\.\d{1,3})*[.)]? +\S)")
SHORT = 60  # characters; a lone heading is joined to the text below it
SEPARATORS = [r"\n\n", r"(?<=[.!?;]) ", r"\n", r" ", r""]


class UnreadablePdf(ValueError):
    """The PDF cannot be used; the message is shown to the user."""


def tidy(markdown: str) -> str:
    """Remove markup that would only disturb reading and searching."""
    text = re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)\s]+\)", r"\1", text)  # keep only the link text
    text = re.sub(r"<br */?>", " ", text)
    text = re.sub(r"</?(?:sup|sub|u|mark)>", "", text)
    text = re.sub(r"\*\*|(?<!\w)_(?=\S)|(?<=\S)_(?!\w)", "", text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return re.sub(r"^\d{1,4}\n\n|\n\n\d{1,4}$", "", text)  # printed page number


def read_pages(path: Path, on_progress: Callable[[float], None] = lambda done: None) -> list[str]:
    """Return the text of every page as light Markdown."""
    try:
        with pymupdf.open(path) as doc:
            locked, count, is_pdf = doc.needs_pass, doc.page_count, doc.is_pdf
    except Exception as error:
        raise UnreadablePdf("This file is damaged or is not a PDF.") from error
    if not is_pdf:
        raise UnreadablePdf("This file is not a PDF.")
    if locked:
        raise UnreadablePdf("This PDF is protected by a password. Remove the password and "
                            "upload it again.")
    if count > MAX_PAGES:
        raise UnreadablePdf(f"This PDF has {count} pages; the limit is {MAX_PAGES}.")

    pages = []
    for start in range(0, count, BATCH):
        numbers = list(range(start, min(start + BATCH, count)))
        read = pymupdf4llm.to_markdown(
            str(path), pages=numbers, page_chunks=True, show_progress=False)
        pages += [tidy(page["text"]) for page in read]
        on_progress(len(pages) / count)
    if sum(map(len, pages)) < max(200, 20 * count):
        raise UnreadablePdf("Almost no text was found. This is probably a scanned PDF of "
                            "poor quality, or it contains only pictures.")
    return pages


def sections(text: str) -> list[str]:
    parts: list[str] = []
    for part in SECTION_START.split(text):
        if parts and len(parts[-1]) < SHORT:
            parts[-1] += "\n\n" + part
        else:
            parts.append(part)
    return parts


def split_pages(pages: list[str], document_id: str, title: str,
                tokenizer: PreTrainedTokenizerBase) -> list[Document]:
    """Split a document into chunks that know their page and heading."""
    text, starts = "", []
    for page in pages:
        if text:
            # A sentence that continues on the next page stays together.
            text += "\n\n" if re.search(r"[.!?:|]\W*$", text) or page.startswith("#") else " "
        starts.append(len(text))
        text += page
    headings = [(m.start(), " ".join(m[1].split()[:15])) for m in HEADING.finditer(text)]
    heading_starts = [start for start, _ in headings]

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=CHUNK_TOKENS, chunk_overlap=30, separators=SEPARATORS,
        is_separator_regex=True, keep_separator="start")
    chunks: list[Document] = []
    start = -1
    for section in sections(text):
        opening = " ".join(HEADING.sub(r"\1", section).split()[:25])
        for index, body in enumerate(splitter.split_text(section)):
            # LangChain's own add_start_index is wrong when the overlap is in tokens.
            start = text.index(body, start + 1)
            if len(re.findall(r"\w", body)) < 20:
                continue
            first = bisect_right(starts, start)
            last = bisect_right(starts, start + len(body) - 1)
            position = bisect_right(heading_starts, start) - 1
            readable = HEADING.sub(r"\1", body)
            chunks.append(Document(
                page_content=readable if index == 0 else f"{opening} ...\n{readable}",
                metadata={
                    "chunk_id": f"{document_id}:{len(chunks) + 1}",
                    "document_id": document_id,
                    "document_title": title,
                    "part": "", "chapter": "", "paragraph": "",
                    "section": headings[position][1] if position >= 0 else "",
                    "page_start": first,
                    "page_end": last,
                    "citation": f"page {first}" if first == last else f"pages {first}-{last}",
                }))
    return chunks
