"""How the chat screen talks to the server about documents."""

import httpx

from .config import SERVER_URL


class ServerError(Exception):
    """The server refused a request; the message is shown to the user."""


def _call(method: str, path: str, **options):
    response = httpx.request(method, f"{SERVER_URL}{path}", timeout=60, **options)
    if response.is_error:
        raise ServerError(response.json().get("error", "The server reported a problem."))
    return response.json()


def list_documents() -> list[dict]:
    return _call("GET", "/documents")


def upload(data: bytes, filename: str) -> str:
    return _call("POST", "/documents", params={"filename": filename}, content=data,
                 headers={"content-type": "application/pdf"})["document_id"]


def delete(document_id: str) -> None:
    _call("DELETE", f"/documents/{document_id}")


def typical_passages(document_id: str) -> list[dict]:
    return _call("GET", f"/documents/{document_id}/passages")
