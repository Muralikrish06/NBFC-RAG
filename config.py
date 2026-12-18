"""Paths and settings shared by all parts of the application."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The two environment variables allow a separate test copy of the application.
DATA_DIR = Path(os.environ.get("DOCUMENT_CHAT_DATA", ROOT / "data"))
PDF_DIR = DATA_DIR / "pdf"
INDEX_DIR = DATA_DIR / "index"
PARAGRAPHS_PATH = INDEX_DIR / "paragraphs.json"
CHROMA_DIR = INDEX_DIR / "chroma"
LIBRARY_DIR = DATA_DIR / "library"  # uploaded documents
SAMPLES_DIR = DATA_DIR / "samples"  # sample questions and answers


@dataclass(frozen=True)
class Source:
    document_id: str  # saved on every chunk; every search is limited to one
    title: str
    path: Path
    last_paragraph: int  # used to check that no paragraph was missed


# Built in, with splitting rules made for its numbered paragraphs (split.py).
# Uploaded PDFs use the general rules in general.py.
KYC = Source(
    document_id="rbi-nbfc-kyc-2025",
    title="RBI (NBFC – Know Your Customer) Directions, 2025",
    path=PDF_DIR / "RBI_NBFC_KYC_Directions_2025_Updated_29Dec2025.pdf",
    last_paragraph=76,
)

COLLECTION = "policy_documents"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
# BGE v1.5 expects this prefix on questions, but not on passages.
QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
MODEL_MAX_TOKENS = 512  # BGE silently ignores anything beyond this
CHUNK_TOKENS = 260
# A cross-encoder that sorts the best search results again; see evals/reranker.py.
RERANKER_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 20
RERANK_THREADS = 6  # this computer's fast cores; more threads were slower
KEYWORD_WEIGHT = 0.1  # against 1.0 for meaning; chosen with evals/retrieval.py

MAX_UPLOAD_MB = 50
MAX_PAGES = 500

SERVER_PORT = int(os.environ.get("DOCUMENT_CHAT_PORT", 8001))
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"

# Without a URL the model runs in Ollama on this computer. With one, questions and
# the passages found for them are sent to that server (see model-server.env).
MODEL_URL = os.environ.get("DOCUMENT_CHAT_MODEL_URL", "")
MODEL_KEY = os.environ.get("DOCUMENT_CHAT_MODEL_KEY", "")
CHAT_MODEL = os.environ.get("DOCUMENT_CHAT_MODEL", "qwen3.5:4b")
CONTEXT_TOKENS = 12288
MAX_TOOL_ROUNDS = 4  # stop a confused model from searching forever
