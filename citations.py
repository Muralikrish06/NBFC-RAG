"""Check an answer against the text that the agent really read.

Its sources must have been read, and its numbers must be in that text.

The RBI document is cited as [para 42, page 41], all others as [page 12].
"""

import json
import re
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, ToolMessage

from .numbers import numbers, written

PARAGRAPH = re.compile(
    r"(?:(?P<part>Annex\s+I{1,2})\b[\s,]*)?\bpara(?:graph)?s?\.?\s*(?P<number>\d{1,2}A?)"
    r"(?P<clause>(?:\.\d+)*(?:\s?\(\w+\))*)"
    r"(?:[\s,]*pages?\s*(?P<first>\d+)(?:\s*[-–]\s*(?P<last>\d+))?)?",
    re.IGNORECASE)
SPAN = r"\d+(?:\s*[-–]\s*\d+)?"
PAGES = re.compile(rf"\b(?:pages?|pp?\.)\s*({SPAN}(?:\s*(?:,|;|&|and)\s*(?:pages?\s*)?{SPAN})*)",
                   re.IGNORECASE)
# [para 42(1), page 41] or (page 12), allowing clause numbers inside.
WORD = r"\b(?:para|pages?|pp?\.)"
BRACKETS = re.compile(
    rf"\[[^\[\]]*{WORD}[^\[\]]*\]"
    rf"|\((?:[^()\[\]]|\([^()]*\))*?{WORD}(?:[^()\[\]]|\([^()]*\))*\)", re.IGNORECASE)


@dataclass(frozen=True)
class Source:
    part: str  # empty for documents that are cited by page only
    number: str
    first_page: int | None
    last_page: int | None

    @property
    def place(self) -> tuple[str, str]:
        return self.part, self.number

    @property
    def pages(self) -> str:
        if self.first_page == self.last_page:
            return f"page {self.first_page}"
        return f"pages {self.first_page}-{self.last_page}"

    @property
    def name(self) -> str:
        if not self.number:
            return self.pages
        return f"para {self.number}" if self.part == "Directions" else \
            f"{self.part}, para {self.number}"


def parse_pages(text: str) -> list[Source]:
    found = []
    for match in PAGES.finditer(text):
        for span in re.findall(SPAN, match[1]):
            numbers = [int(n) for n in re.findall(r"\d+", span)]
            found.append(Source("", "", numbers[0], numbers[-1]))
    return found


def parse_paragraphs(text: str) -> list[Source]:
    found = []
    for match in PARAGRAPH.finditer(text):
        part = "Directions"
        if match["part"]:
            part = "Annex II" if match["part"].lower().endswith("ii") else "Annex I"
        first = int(match["first"]) if match["first"] else None
        last = int(match["last"]) if match["last"] else first
        found.append(Source(part, match["number"].upper(), first, last))
    return found


def tool_text(message: ToolMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "\n".join(b["text"] for b in message.content
                     if isinstance(b, dict) and b.get("type") == "text")


def passages_read(messages: list) -> list[tuple[Source, dict[str, str]]]:
    """Every passage, paragraph or page the tools returned, in search order."""
    found = []
    for message in messages:
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        try:
            data = json.loads(tool_text(message))
        except json.JSONDecodeError:
            continue
        for item in data.get("passages", [data]):
            citation = item.get("citation", "")
            for source in parse_paragraphs(citation) or parse_pages(citation):
                found.append((source, {"citation": citation, "text": item["text"]}))
    return found


def cited(answer: str, by_page: bool = False) -> list[Source]:
    """Citations inside brackets. by_page: the document has no paragraph numbers."""
    found = []
    for match in BRACKETS.finditer(answer):
        # Some parts of a numbered document, such as its introduction, have only a page.
        found += (not by_page and parse_paragraphs(match[0])) or parse_pages(match[0])
    return found


def is_by_page(read: list[tuple[Source, dict[str, str]]]) -> bool:
    return bool(read) and not any(source.number for source, _ in read)


def covers(source: Source, claim: Source) -> bool:
    """Whether a cited place lies within a place that was read."""
    return source.place == claim.place and (
        claim.first_page is None
        or source.first_page <= claim.first_page and claim.last_page <= source.last_page)


def problems(answer: str, messages: list) -> list[str]:
    """Reasons why the citations in an answer cannot be trusted."""
    read = passages_read(messages)
    by_page = is_by_page(read)
    citations = cited(answer, by_page)
    if not citations:
        example = "[page 12]" if by_page else "[para 42, page 41]"
        return [f"The answer has no citation such as {example}."]
    wrong = []
    for claim in citations:
        same = [source for source, _ in read if source.place == claim.place]
        if any(covers(source, claim) for source in same):
            continue
        if claim.number and same:
            shown = ", ".join(sorted({source.pages for source in same}))
            wrong.append(f"{claim.name} is on {shown}, not {claim.first_page}.")
        else:
            wrong.append(f"{claim.name} was not in the tool results.")
    return list(dict.fromkeys(wrong))


def invented_numbers(answer: str, messages: list, title: str = "") -> list[str]:
    """Numbers in an answer that are in neither the text read nor the question."""
    read = passages_read(messages)
    text = BRACKETS.sub(" ", answer)
    if not is_by_page(read):
        text = PARAGRAPH.sub(" ", text)  # problems() checks those
    text = re.sub(r"^\s*\d+[.)]\s", " ", text, flags=re.MULTILINE)  # numbered list
    questions = [m.text for m in messages
                 if isinstance(m, HumanMessage) and not m.additional_kwargs.get("from_check")]
    known = numbers(title)
    for source in [*questions, *(p["text"] for _, p in read), *(p["citation"] for _, p in read)]:
        known |= numbers(source)
    return [f"{written(n)} is not in the tool results; leave it out and "
            "give only the facts as written, without calculating."
            for n in sorted(numbers(text) - known)]


def shared_words(claim: str, text: str) -> int:
    """How much a passage has in common with a claim; numbers count more."""
    common = set(re.findall(r"\w+", claim.lower())) & set(re.findall(r"\w+", text.lower()))
    return sum(3 if word.isdigit() else 1 for word in common)


def set_pages(answer: str, messages: list) -> str:
    """Give each citation the pages of the passage that best matches its line."""
    read = passages_read(messages)
    by_page = is_by_page(read)

    def best(claim: Source, line: str) -> Source | None:
        options = [(s, p) for s, p in read
                   if (covers(s, claim) if by_page else s.place == claim.place)]
        if not options:
            return None
        return max(options, key=lambda o: shared_words(line, o[1]["text"]))[0]

    def fix_line(line: str) -> str:
        words = BRACKETS.sub("", line) or answer

        def paragraph(match: re.Match) -> str:
            claim = parse_paragraphs(match[0])[0]
            source = best(claim, words)
            return f"{claim.name}{match['clause']}, {source.pages}" if source else match[0]

        def pages(match: re.Match) -> str:
            found = [best(claim, words) or claim for claim in parse_pages(match[0])]
            return ", ".join(dict.fromkeys(source.pages for source in found))

        def bracket(match: re.Match) -> str:
            return PAGES.sub(pages, match[0]) if by_page else PARAGRAPH.sub(paragraph, match[0])

        return BRACKETS.sub(bracket, line)

    return "\n".join(fix_line(line) for line in answer.split("\n"))


def passages_cited(answer: str, messages: list) -> list[dict[str, str]]:
    """The text behind the citations in an answer, best match first."""
    read = passages_read(messages)
    claims = cited(answer, is_by_page(read))
    found = {p["text"]: p for s, p in read if any(covers(s, claim) for claim in claims)}
    return sorted(found.values(), key=lambda p: shared_words(answer, p["text"]), reverse=True)
