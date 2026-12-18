"""The server that owns the documents.

It offers two things on http://127.0.0.1:8001
  /mcp         MCP tools, with which the AI agent searches and reads documents
  /documents   uploading, listing and deleting, for the chat screen only

Run: uv run python -m nbfc_rag.server
"""

import json
import re
from functools import cache
from typing import Annotated, Literal

from anyio import to_thread
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from .config import KYC, MAX_UPLOAD_MB, PARAGRAPHS_PATH, SERVER_PORT
from .index import load_embeddings, load_reranker
from .library import Library

Part = Literal["Directions", "Annex I", "Annex II"]
PORTION_CHARS = 8000  # about 2,000 tokens, so a small local model can read it
DocumentId = Annotated[str, Field(description="The document to use")]

mcp = FastMCP(
    "document-chat",
    instructions=("Search and read the user's documents. Use search_document to find passages. "
                  "Always quote the citation of what you use."))
read_only = {"readOnlyHint": True, "openWorldHint": False}


@cache
def library() -> Library:
    return Library(load_embeddings(offline=True), reranker=load_reranker(offline=True))


# MCP tools for the agent


class Passage(BaseModel):
    citation: str
    text: str


class SearchResult(BaseModel):
    passages: list[Passage]


class Reading(BaseModel):
    citation: str
    portion: int
    total_portions: int
    text: str


def paragraph_number(value: str) -> str:
    """Accept "42", "para 42" and "42(1)"; all mean paragraph 42."""
    found = re.search(r"\d{1,2}A?(?![\dA-Za-z])", value.upper())
    if not found:
        raise ToolError(f"'{value}' is not a paragraph number. Use a number such as 42.")
    return found[0]


def portions(text: str) -> list[str]:
    """Cut a very long text between lines."""
    parts = [""]
    for line in text.split("\n"):
        if parts[-1] and len(parts[-1]) + len(line) > PORTION_CHARS:
            parts.append("")
        parts[-1] += ("\n" if parts[-1] else "") + line
    return parts


def reading(citation: str, text: str, portion: int) -> Reading:
    parts = portions(text)
    if portion > len(parts):
        raise ToolError(f"This text has only {len(parts)} portion(s).")
    return Reading(citation=citation, portion=portion, total_portions=len(parts),
                   text=parts[portion - 1])


@mcp.tool(annotations=read_only)
def search_document(
    question: Annotated[str, Field(min_length=2, max_length=1000, description=(
        "What to look for, as a full question or key terms"))],
    document_id: DocumentId,
    part: Annotated[Part | None, Field(description=(
        "Only for the RBI document. Directions = the main KYC rules; Annex I = freezing assets "
        "under UAPA (terrorism); Annex II = freezing assets under the WMD Act"))] = None,
    paragraph: Annotated[str | None, Field(description=(
        "Only for the RBI document. Search only inside this paragraph, e.g. 42"))] = None,
    max_results: Annotated[int, Field(ge=1, le=10)] = 5,
) -> SearchResult:
    """Find passages of the document that relate to a question.

    Returns the closest passages, best first, each with a citation. It always
    returns the nearest text, even when the document does not answer the
    question, so check that a passage really contains the answer.
    """
    filters = {}
    if part:
        filters["part"] = part
    if paragraph:
        filters["paragraph"] = paragraph_number(paragraph)
    try:
        hits = library().search(document_id, question, k=max_results, **filters)
    except LookupError as error:
        raise ToolError(str(error)) from error
    return SearchResult(passages=[
        Passage(citation=h.document.metadata["citation"], text=h.document.page_content)
        for h in hits])


@mcp.tool(annotations=read_only)
def get_page(
    page: Annotated[int, Field(ge=1, description="Page number, e.g. 12")],
    document_id: DocumentId,
    portion: Annotated[int, Field(ge=1, description=(
        "Long pages are returned in portions; ask for 2, 3... to continue"))] = 1,
) -> Reading:
    """Read one whole page of the document, when a search passage is incomplete."""
    try:
        text = library().page(document_id, page)
    except LookupError as error:
        raise ToolError(str(error)) from error
    return reading(f"page {page}", text, portion)


@cache
def paragraphs() -> dict[tuple[str, str], dict]:
    records = json.loads(PARAGRAPHS_PATH.read_text(encoding="utf-8"))
    return {(r["part"], r["number"]): r for r in records}


@mcp.tool(annotations=read_only)
def get_paragraph(
    number: Annotated[str, Field(description="Paragraph number, e.g. 42")],
    part: Annotated[Part, Field(description=(
        "Directions (main rules, paragraphs 1-76), Annex I or Annex II"))] = "Directions",
    portion: Annotated[int, Field(ge=1, description=(
        "Long paragraphs are returned in portions; ask for 2, 3... to continue"))] = 1,
    document_id: DocumentId = KYC.document_id,
) -> Reading:
    """Read one numbered paragraph of the RBI KYC rules in full.

    Use it when a search passage is incomplete, or when a rule refers to
    another one, such as "as per paragraph 23".
    """
    if document_id != KYC.document_id:
        raise ToolError("Only the RBI document can be read by paragraph. Use get_page.")
    wanted = paragraph_number(number)
    record = paragraphs().get((part, wanted))
    if not record:
        available = [n for p, n in paragraphs() if p == part and n[0].isdigit()]
        raise ToolError(f"{part} has no paragraph {wanted}. It has paragraphs "
                        f"{available[0]} to {available[-1]}.")
    first, last = record["page_start"], record["page_end"]
    pages = f"page {first}" if first == last else f"pages {first}-{last}"
    where = f"para {wanted}" if part == "Directions" else f"{part}, para {wanted}"
    return reading(f"{where}, {pages}", record["text"], portion)


# Document management for the chat screen. These are not MCP tools, so the AI
# model can never add or delete a document.


def problem(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def from_this_computer(request: Request) -> bool:
    """Refuse requests that a website in the user's browser tries to make."""
    host = request.headers.get("host", "").rsplit(":", 1)[0]
    return host in {"127.0.0.1", "localhost"} and "origin" not in request.headers


@mcp.custom_route("/documents", methods=["GET", "POST"])
async def documents(request: Request) -> JSONResponse:
    if not from_this_computer(request):
        return problem("Not allowed", 403)
    if request.method == "GET":
        return JSONResponse(await to_thread.run_sync(library().documents))
    data = bytearray()
    async for piece in request.stream():
        data += piece
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            return problem(f"The file is larger than {MAX_UPLOAD_MB} MB.", 413)
    if not data:
        return problem("The file is empty.", 400)
    name = request.query_params.get("filename", "document.pdf")
    document_id = await to_thread.run_sync(library().add, bytes(data), name)
    return JSONResponse({"document_id": document_id}, status_code=202)


@mcp.custom_route("/documents/{document_id}", methods=["DELETE"])
async def delete_document(request: Request) -> JSONResponse:
    if not from_this_computer(request):
        return problem("Not allowed", 403)
    try:
        await to_thread.run_sync(library().delete, request.path_params["document_id"])
    except LookupError as error:
        return problem(str(error), 404)
    except ValueError as error:
        return problem(str(error), 409)
    return JSONResponse({"deleted": True})


@mcp.custom_route("/documents/{document_id}/passages", methods=["GET"])
async def passages(request: Request) -> JSONResponse:
    """Typical passages, from which the sample questions are written."""
    if not from_this_computer(request):
        return problem("Not allowed", 403)
    try:
        found = await to_thread.run_sync(
            library().typical_passages, request.path_params["document_id"], 10)
    except LookupError as error:
        return problem(str(error), 404)
    return JSONResponse(found)


def main() -> None:
    library()  # load now, so the first question is not slow
    # 127.0.0.1: only programs on this computer can connect.
    mcp.run(transport="http", host="127.0.0.1", port=SERVER_PORT, show_banner=False)


if __name__ == "__main__":
    main()
