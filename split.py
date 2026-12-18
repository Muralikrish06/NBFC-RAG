"""Load a PDF with LangChain and split it along its own numbering.

PyMuPDFLoader reads the pages. The text is cut at each numbered paragraph, then
RecursiveCharacterTextSplitter cuts long paragraphs at (1), (i), (a) and, only
if needed, at sentence ends. A chunk never mixes two paragraphs, and each
definition gets its own chunk so that "what is X?" finds exactly X.
"""

import re
from dataclasses import asdict, dataclass

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import PreTrainedTokenizerBase

from .config import CHUNK_TOKENS, Source

PAGE_BREAK = ""  # marks where a page starts, removed before storing
DISTRIBUTION = "Distribution list"

BOUNDARY = re.compile(
    r"^(?:"
    r"(?P<chapter>Chapter[ -]+[IVX]+ ?[–-].*(?:(?<=- )\n.*|(?<=-)\n.*)?)"
    r"|Annex – (?P<annex>I+) ?$"
    r"|(?P<section>[A-F]\.[ ]+(?:\n)?\S.*)"
    r"|(?P<number>\d{1,2}A?)\.(?=\s)"
    r"|(?P<to>To, *$)"
    r")", re.MULTILINE)

# Line starts that begin a new clause; all other line breaks are just wrapping.
CLAUSE_START = (r"(?:\([0-9]{1,2}\)|\([a-z]{1,5}\)|[ivx]{1,4}\.|\d{1,2}\.\d|•"
                r"|\[?(?:Provided|Explanation|Illustration|Note)\b)")
DEFINITION_START = re.compile(r"\n(?=\([ivx]+\) ['‘])")
SEPARATORS = [
    r"\n(?=\d{1,2}\.\d)",
    r"\n(?=\(\d{1,2}\) )",
    r"\n(?=\[?(?:Provided|Explanation))",
    r"\n(?=\([ivx]+\) )",
    r"\n(?=\([a-z]\) )",
    r"\n",
    r"(?<=[.;]) ",
    r" ",
    r"",
]


@dataclass
class Paragraph:
    document_id: str
    part: str  # "Directions", "Annex I" or "Annex II"
    chapter: str
    section: str
    number: str
    page_start: int
    page_end: int
    text: str  # still holds PAGE_BREAK marks until split_paragraphs()

    @property
    def label(self) -> str:
        name = f"Paragraph {self.number}" if self.number[0].isdigit() else self.number
        return name if self.part == "Directions" else f"{self.part}, {name}"


def load_text(source: Source) -> tuple[str, dict[int, str]]:
    """Return the whole text with page marks, and footnotes by page."""
    text, footnotes = "", {}
    for doc in PyMuPDFLoader(str(source.path)).load():
        page = doc.metadata["page"] + 1
        content = doc.page_content
        if page == 1:
            content = ""  # cover and table of contents
        content = re.sub(rf"^\s*{page}\s*\n", "", content)  # printed page number
        if note := re.search(r"\n\s*1\s+(Inserted with effect.*)\Z", content, re.DOTALL):
            footnotes[page] = " ".join(note[1].split())
            content = content[:note.start()]
        content = re.sub(r"\[\s*1(?=Explanation)", "[", content)  # footnote marker
        text += f"{PAGE_BREAK}\n{content.strip()}\n"
    return text, footnotes


def unwrap(text: str) -> str:
    """Undo line wrapping, keeping one line per clause."""
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(rf"(?<=\w-) ?\n({PAGE_BREAK}?)\n?(?=\w)", r"\1", text)  # "Money-\nLaundering"
    text = re.sub(rf"\s*\n\s*(?!{CLAUSE_START})", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    # The PDF has stray spaces inside words: "cross- border", "FIU- IND".
    text = re.sub(r"(?<=[A-Za-z])- (?!and\b|or\b)(?=[A-Za-z])", "-", text)
    return re.sub(r" +", " ", text).strip()


def flat(text: str) -> str:
    return " ".join(text.replace(PAGE_BREAK, " ").split())


def load_paragraphs(source: Source) -> list[Paragraph]:
    text, footnotes = load_text(source)
    part, chapter, section, number, last = "Directions", "", "", "Introduction", 0
    paragraphs: list[Paragraph] = []
    begin = 0

    def close(end: int) -> None:
        raw = text[begin:end]
        if not flat(raw):
            return
        page_start = text.count(PAGE_BREAK, 0, begin)
        stripped = raw.lstrip()
        while stripped.startswith(PAGE_BREAK):
            page_start += 1
            stripped = stripped[1:].lstrip()
        stripped = stripped.rstrip(f"{PAGE_BREAK} \n")
        page_end = page_start + stripped.count(PAGE_BREAK)
        body = unwrap(stripped)
        for page, note in footnotes.items():
            if page_start <= page < page_end:
                body += f"\nNote: {note}"
        paragraphs.append(Paragraph(source.document_id, part, chapter, section, number,
                                    page_start, page_end, body))

    for match in BOUNDARY.finditer(text):
        if match["number"]:
            found = match["number"]
            # Accept only the next number, so wrapped text is never a paragraph.
            is_next = found == str(last + 1) or found == f"{last}A"
            starts_at_2 = part == "Annex I" and last == 0 and found == "2"
            if not (is_next or starts_at_2):
                continue
        elif part != "Directions" and (match["section"] or match["chapter"]):
            continue
        elif match["to"] and part == "Directions":
            continue

        close(match.start())
        begin = match.end()
        if match["chapter"]:
            chapter, section = flat(match["chapter"]), ""
        elif match["section"]:
            section = flat(match["section"])
        elif match["annex"]:
            part, chapter, section = f"Annex {match['annex']}", "", ""
            number, last = "Preamble", 0
        elif match["to"]:
            number = DISTRIBUTION
        else:
            number = match["number"]
            last = int(number.rstrip("A"))
    close(len(text))
    return paragraphs


def split_paragraphs(source: Source, paragraphs: list[Paragraph],
                     tokenizer: PreTrainedTokenizerBase) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=CHUNK_TOKENS, chunk_overlap=0, separators=SEPARATORS,
        is_separator_regex=True, keep_separator="start")
    chunks = []
    for p in paragraphs:
        if p.number == DISTRIBUTION:
            continue  # postal addresses only
        opening = " ".join(flat(p.text).split()[:25])
        page = p.page_start
        blocks = DEFINITION_START.split(p.text) if "Definitions" in p.section else [p.text]
        pieces = [piece for block in blocks for piece in splitter.split_text(block)]
        for index, piece in enumerate(pieces, start=1):
            breaks = piece.count(PAGE_BREAK)
            first = page + (1 if piece.lstrip().startswith(PAGE_BREAK) else 0)
            final = page + breaks - (1 if piece.rstrip().endswith(PAGE_BREAK) else 0)
            page += breaks
            body = re.sub(r" *\n *", "\n", re.sub(r" * *", " ", piece)).strip()
            if not body:
                continue
            # Later chunks repeat the paragraph's opening words, so they make
            # sense when read alone.
            heading = p.label if index == 1 else f"{p.label}: {opening} ..."
            where = f"para {p.number}" if p.number[0].isdigit() else p.number
            if p.part != "Directions":
                where = f"{p.part}, {where}"
            pages = f"page {first}" if first == final else f"pages {first}-{final}"
            part = p.part.lower().replace(" ", "-")
            chunks.append(Document(page_content=f"{heading}\n{body}", metadata={
                "chunk_id": f"{source.document_id}:{part}:{p.number.lower()}:{index}",
                "document_id": source.document_id,
                "document_title": source.title,
                "part": p.part,
                "chapter": p.chapter,
                "section": p.section,
                "paragraph": p.number,
                "page_start": first,
                "page_end": final,
                "citation": f"{where}, {pages}",
            }))
    return chunks


def as_record(p: Paragraph) -> dict:
    """A whole paragraph, ready to save for looking up by number."""
    text = re.sub(r" * *", " ", p.text)
    return asdict(p) | {"text": re.sub(r" *\n *", "\n", text).strip()}
