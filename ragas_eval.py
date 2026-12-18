"""Score the chatbot's answers with Ragas. Another model is the judge (model-server.env).

The questions are about the RBI document, with correct answers written from its
text. An empty answer means that the document does not contain one.

Run (with the app running):
    uv run --group eval python evals/ragas_eval.py          # the server model answers
    uv run --group eval python evals/ragas_eval.py local    # the local model answers
"""

import asyncio
import json
import math
import os
import statistics
import sys
import time
import uuid
from pathlib import Path

FOLDER = Path(__file__).parent
SERVER = dict(line.split("=", 1) for line in
              (FOLDER.parent / "model-server.env").read_text(encoding="utf-8").split()
              if line.startswith("DOCUMENT_CHAT_"))
os.environ["RAGAS_DO_NOT_TRACK"] = "true"  # Ragas reports its use to its makers otherwise
if sys.argv[1:] not in ([], ["server"], ["local"]):
    sys.exit("Use: ragas_eval.py [server|local]")
if sys.argv[1:] != ["local"]:
    os.environ.update(SERVER)  # before config is imported

import instructor  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402
from ragas.embeddings import HuggingFaceEmbeddings  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import (AnswerAccuracy, AnswerRelevancy,  # noqa: E402
                                       ContextPrecisionWithReference, ContextRecall, Faithfulness)

from nbfc_rag.agent import (NOT_CONFIRMED, NOT_FOUND, ask, build_agent, instructions,  # noqa: E402
                            load_model, load_tools, tools_for)
from nbfc_rag.citations import BRACKETS, passages_read  # noqa: E402
from nbfc_rag.config import CHAT_MODEL, EMBEDDING_MODEL, KYC  # noqa: E402

JUDGE = SERVER["DOCUMENT_CHAT_JUDGE_MODEL"]
AT_ONCE = 4  # judge calls; the server is shared with other projects
LIMIT = 0.7  # scores below this are listed


def metrics() -> dict:
    """Each metric with the parts of a result that it needs."""
    client = AsyncOpenAI(base_url=SERVER["DOCUMENT_CHAT_JUDGE_URL"], timeout=180,
                         api_key=SERVER.get("DOCUMENT_CHAT_JUDGE_KEY") or "none")
    # MD_JSON: the judge's server cannot force a model to reply in a fixed format.
    judge = llm_factory(JUDGE, client=client, temperature=0, max_tokens=4096,
                        mode=instructor.Mode.MD_JSON)
    embeddings = HuggingFaceEmbeddings(model=EMBEDDING_MODEL, device="cpu")
    question, answer = ("user_input",), ("response",)
    found, correct = ("retrieved_contexts",), ("reference",)
    return {
        "context_precision": (ContextPrecisionWithReference(llm=judge), question + correct + found),
        "context_recall": (ContextRecall(llm=judge), question + correct + found),
        "faithfulness": (Faithfulness(llm=judge), question + answer + found),
        "answer_relevancy": (AnswerRelevancy(llm=judge, embeddings=embeddings), question + answer),
        "answer_accuracy": (AnswerAccuracy(llm=judge), question + answer + correct),
    }


async def collect(questions: list[dict]) -> list[dict]:
    """Ask the chatbot every question, each in a new conversation."""
    document = {"document_id": KYC.document_id, "title": KYC.title, "kind": "rbi"}
    agent = build_agent(load_model(), tools_for(document, await load_tools()),
                        instructions(document), document["title"])
    rows = []
    for item in questions:
        started = time.time()
        turn = await ask(agent, item["question"], str(uuid.uuid4()))
        texts = [f"{p['citation']}: {p['text']}" for _, p in passages_read(turn)]
        rows.append({"user_input": item["question"], "reference": item["answer"],
                     "shown": turn[-1].text,
                     "response": BRACKETS.sub("", turn[-1].text).strip(),
                     "retrieved_contexts": list(dict.fromkeys(texts)),
                     "seconds": round(time.time() - started, 1)})
        print(f"  {rows[-1]['seconds']:5.1f}s  {item['question']}", flush=True)
    return rows


async def judge_all(rows: list[dict]) -> None:
    gate, checks = asyncio.Semaphore(AT_ONCE), metrics()

    async def one(row: dict, name: str) -> None:
        metric, needs = checks[name]
        async with gate:
            try:
                value = float((await metric.ascore(**{n: row[n] for n in needs})).value)
            except Exception as error:
                row.setdefault("errors", {})[name] = repr(error)[:300]
                value = math.nan
        row["scores"][name] = None if math.isnan(value) else round(value, 3)

    for row in rows:
        row["scores"] = {}
    await asyncio.gather(*(one(row, name) for row in rows for name in checks))


async def main() -> None:
    questions = json.loads((FOLDER / "ragas_questions.json").read_text(encoding="utf-8"))
    print(f"Answers by {CHAT_MODEL}, judged by {JUDGE}")
    if CHAT_MODEL == JUDGE:
        print("Warning: this model judges its own answers, so the scores may be too high.")
    rows = await collect(questions)
    answerable = [r for r in rows if r["reference"]]
    refused = [r for r in answerable if r["shown"] in (NOT_FOUND, NOT_CONFIRMED)]
    other = [r for r in rows if not r["reference"]]
    await judge_all(answerable)

    print(f"\nRAGAS SCORES, {len(answerable)} questions (0 = bad, 1 = perfect)")
    for name in answerable[0]["scores"]:
        scores = [r["scores"][name] for r in answerable if r["scores"][name] is not None]
        failed = len(answerable) - len(scores)
        average = f"{statistics.mean(scores):.2f}" if scores else "none"
        print(f"  {name:20}{average}" + (f"   ({failed} could not be scored)" if failed else ""))
    print(f"\nQuestions with an answer that were refused: {len(refused)} of {len(answerable)}")
    print("Questions without an answer in the document (read these yourself):")
    for row in other:
        print(f"  {row['user_input']} => {row['shown']}")
    print(f"Median answer time: {statistics.median(r['seconds'] for r in rows):.1f}s")
    print(f"\nScores below {LIMIT}:")
    for row in answerable:
        low = {n: s for n, s in row["scores"].items() if s is not None and s < LIMIT}
        if low:
            print(f"  {low}  {row['user_input']}\n      => {row['shown']}")

    (FOLDER / "results").mkdir(exist_ok=True)
    path = FOLDER / "results" / f"ragas-{CHAT_MODEL.replace(':', '-')}.json"
    path.write_text(json.dumps({"answers_by": CHAT_MODEL, "judge": JUDGE, "rows": rows},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nDetails: {path.relative_to(FOLDER.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
