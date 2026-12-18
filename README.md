# Chat with a PDF

Upload a PDF, wait until the chatbot is ready, and ask questions about it.
Answers come only from the selected document, with the page and the source text.
Everything runs on this computer, unless you choose a model server.

## Start

You need [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) and, for scanned PDFs, Tesseract.

```
ollama pull qwen3.5:4b                # once
uv run python -m nbfc_rag.ingest      # once: prepares the built-in RBI document
./run.sh
```

Open http://127.0.0.1:8501. Ctrl+C stops everything.

### With a model server

`./run.sh server` uses the OpenAI-compatible server named in `model-server.env`, which must allow tool calling:

```
DOCUMENT_CHAT_MODEL_URL=https://your-server/v1
DOCUMENT_CHAT_MODEL=model-name
DOCUMENT_CHAT_MODEL_KEY=
```

Questions, recent chat and the passages found, plus passages for the sample questions, are sent to that server. The PDF file, search and index stay on this computer.

## How it works

```
Streamlit (app.py) -- upload --> server.py --> library.py: read, split, embed, store
        |                           |
        +--> LangGraph agent -- MCP tools --> search_document, get_page, get_paragraph
```

| File in `src/nbfc_rag` | Purpose |
|---|---|
| `general.py` | Reads and splits any PDF at headings, numbered clauses and sentences |
| `split.py`, `ingest.py` | Special rules for the RBI KYC document |
| `library.py` | Adds, searches and deletes documents |
| `index.py` | Search: Chroma (meaning) and BM25 (words), then a cross-encoder sorts the results again |
| `server.py`, `client.py` | MCP tools for the agent; upload address for the screen |
| `agent.py`, `citations.py`, `numbers.py` | Answers questions; checks every citation and number |
| `samples.py` | Writes the sample questions and answers |
| `config.py` | Models, limits and folders |

Uploaded documents are kept in `data/library` until they are deleted on screen.

## How invented answers are stopped

These checks are the same for every document:

1. The AI must search the document before it answers.
2. Every cited page must have been read, and every number must be in the text that was read or in the question.
3. A draft that fails is corrected once. If it fails again, it is not shown.
4. Drafts are never shown, only the checked answer.

The checks cannot notice a real number from the document used for the wrong thing.

## Check

```
uv run pytest -q                                  # all automatic checks
uv run python evals/retrieval.py                  # recall@k, context precision@k, MRR
uv run python evals/reranker.py                   # the search with and without the cross-encoder
uv run --group eval python evals/ragas_eval.py    # Ragas scores of the answers; needs run.sh and the judge in model-server.env
uv run python evals/compare_models.py qwen3.5:4b  # 20 questions; needs run.sh, about 12 minutes
```

## Limits

- PDFs up to 50 MB and 500 pages. English works best.
- Pictures, charts and complicated tables may be read poorly.
- Answers are written by a small AI model. Check the source text before relying on them.
