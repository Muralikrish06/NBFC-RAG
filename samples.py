"""Write sample questions and answers for a document with the local model."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from .config import SAMPLES_DIR
from .numbers import numbers

WANTED = 4
PROMPT = """Read this passage from the document "{title}".

<passage>
{text}
</passage>

Write one question that a reader of the document might ask, which this passage fully answers, and the short answer.
- The question must make sense alone. Name the subject; never write "this passage", "the text", "the author", "this section" or "the table".
- The answer is one or two sentences, uses only facts from the passage, and copies numbers exactly.
- If the passage has no clear fact to ask about (for example a list of names, a formula or a fragment), set useful to false."""
VAGUE = re.compile(r"\b(passage|excerpt|this (text|section|table|figure|example|document)|"
                   r"the (text|author|above|table|figure|reader)|"
                   r"(table|figure|example|section|worksheet|appendix|chapter)\s+[\dA-Z][\d.-]*)\b",
                   re.IGNORECASE)


class Sample(BaseModel):
    useful: bool = Field(description="false if the passage has no clear fact to ask about")
    question: str
    answer: str


def load(document_id: str) -> list[dict]:
    path = SAMPLES_DIR / f"{document_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))["samples"] if path.exists() else []


def finished(document_id: str) -> bool:
    path = SAMPLES_DIR / f"{document_id}.json"
    return path.exists() and json.loads(path.read_text(encoding="utf-8"))["finished"]


def save(document_id: str, samples: list[dict], done: bool) -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLES_DIR / f"{document_id}.json").write_text(
        json.dumps({"finished": done, "samples": samples}, ensure_ascii=False, indent=1),
        encoding="utf-8")


def acceptable(sample: Sample, text: str) -> bool:
    """Reject vague questions, and answers with numbers that are not in the passage."""
    return (sample.useful and sample.question.strip().endswith("?")
            and 10 < len(sample.answer.strip()) < 600
            and not VAGUE.search(sample.question + " " + sample.answer)
            and not re.search(r"[$\\]|O ?\(", sample.question + sample.answer)  # formulas
            and numbers(sample.question + " " + sample.answer) <= numbers(text))


async def when_free(start: Callable[[], Awaitable], is_busy: Callable[[], bool]):
    """Run a model call, but give way at once to a question from the user."""
    while True:
        while is_busy():
            await asyncio.sleep(0.5)
        call = asyncio.ensure_future(start())
        try:
            while not call.done() and not is_busy():
                await asyncio.wait({call}, timeout=0.3)
            if call.done():
                return call.result()
        finally:
            call.cancel()


async def write_samples(document: dict, passages: list[dict], model: BaseChatModel,
                        is_busy: Callable[[], bool] = lambda: False) -> list[dict]:
    """Create samples one by one; each is saved as soon as it is ready."""
    writer = model.with_structured_output(Sample, method="json_schema")
    samples: list[dict] = []
    # Every second passage first, so the samples cover the whole document.
    for passage in passages[::2] + passages[1::2]:
        prompt = PROMPT.format(title=document["title"], text=passage["text"])
        try:
            sample = await when_free(lambda: writer.ainvoke(prompt), is_busy)
        except ValueError:  # the model did not return valid JSON
            continue
        if sample and acceptable(sample, passage["text"]):
            samples.append({"question": sample.question.strip(), "answer": sample.answer.strip(),
                            "citation": passage["citation"], "text": passage["text"]})
            if len(samples) == WANTED:
                break
            save(document["document_id"], samples, done=False)
    save(document["document_id"], samples, done=True)
    return samples
