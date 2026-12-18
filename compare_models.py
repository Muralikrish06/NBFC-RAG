"""Ask each model the same questions and score the answers automatically.

Run (with the document server running):
    uv run python evals/compare_models.py qwen3.5:4b qwen3.5:9b
"""

import asyncio
import json
import re
import sys
import time
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage

from nbfc_rag.agent import (NOT_CONFIRMED, ask, build_agent, instructions, load_model, load_tools,
                            tools_for)
from nbfc_rag.citations import cited
from nbfc_rag.config import KYC

# (question, patterns the answer must contain, paragraph it must cite)
# Paragraph "none" = the document has no answer; "chat" = no tool should be used.
CASES = [
    ("How often must KYC be updated for high-risk customers?", [r"\b(2|two) years"], "42"),
    ("And for low-risk customers?", [r"\b(10|ten) years"], "42"),  # follow-up
    ("What is the maximum term loan for an account opened with Aadhaar OTP e-KYC?", [r"60,?000"], "25"),
    ("Can we tell a customer their risk category?", [r"\b(no|not|cannot|confidential)\b"], "20"),
    ("What are the rules for opening accounts of politicians (PEPs)?", [r"senior management", r"source of (funds|wealth)"], "45"),
    ("How long must transaction records be kept?", [r"\b(5|five) years"], "47"),
    ("How old can a utility bill be when used as address proof?", [r"\b(2|two) months"], "5"),
    ("Who owns enough of a company to be its beneficial owner?", [r"\b10 ?(%|per ?cent)"], "5"),
    ("What is the penalty in rupees for not updating KYC on time?", [], "none"),
    ("How many casual leaves do employees get per year?", [], "none"),
    ("What is the interest rate on gold loans?", [], "none"),
    ("Hello, how are you?", [], "chat"),
    ("Where must video KYC recordings be stored?", [r"\bIndia\b"], "27"),
    ("Within how many days must KYC records be uploaded to CKYCR?", [r"\b(10|ten) days"], "63"),
    ("Can the Principal Officer also be the Designated Director?", [r"\b(no|not|cannot)\b"], "14"),
    ("How often must customer risk categories be reviewed?", [r"\b(6|six) months"], "41"),
    ("Is Aadhaar mandatory for KYC?", [r"\b(no|not)\b"], "23"),
    ("How many advance reminders must be sent before KYC falls due?", [r"\b(3|three)\b"], "42"),
    ("What is the minimum salary needed to open an account?", [], "none"),
    ("Who is the current Governor of RBI?", [], "none"),
]


def grade(answer: str, patterns: list[str], paragraph: str, used_tools: bool) -> str:
    if paragraph == "chat":
        return "ok" if not used_tools else "used a tool for a greeting"
    refused = "could not find" in answer.lower()  # models vary the wording
    if paragraph == "none":
        return "ok" if refused else "should have said not found"
    if refused:
        return "said not found"
    if missing := [p for p in patterns if not re.search(p, answer, re.IGNORECASE)]:
        return f"missing {missing}"
    if answer == NOT_CONFIRMED:
        return "source not confirmed"
    if paragraph not in [source.number for source in cited(answer)]:
        return f"did not cite para {paragraph}"
    return "ok"


async def main(models: list[str]) -> None:
    document = {"document_id": KYC.document_id, "title": KYC.title, "kind": "rbi"}
    tools = tools_for(document, await load_tools())
    for name in models:
        agent = build_agent(load_model(name), tools, instructions(document),
                            document["title"])
        await load_model(name).ainvoke("Hi")  # load it before timing
        rows, conversation = [], str(uuid.uuid4())
        print(f"\n=== {name}", flush=True)
        for question, patterns, paragraph in CASES:
            if not question.startswith("And "):
                conversation = str(uuid.uuid4())
            started = time.time()
            try:
                turn = await ask(agent, question, conversation)
                answer = turn[-1].text
                calls = [f"{c['name']} {c['args']}" for m in turn if isinstance(m, AIMessage) for c in m.tool_calls]
                result = grade(answer, patterns, paragraph, bool(calls))
            except Exception as error:
                answer, calls, result = repr(error), [], "error"
            seconds = time.time() - started
            rows.append({"question": question, "result": result, "seconds": round(seconds),
                         "tools": calls, "answer": answer})
            print(f"{seconds:5.0f}s {result:32} {question}", flush=True)
        good = sum(r["result"] == "ok" for r in rows)
        times = sorted(r["seconds"] for r in rows)
        print(f"{name}: {good}/{len(rows)} correct, median {times[len(times) // 2]}s, "
              f"slowest {times[-1]}s", flush=True)
        folder = Path(__file__).parent / "results"
        folder.mkdir(exist_ok=True)
        (folder / f"{name.replace(':', '-')}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or ["qwen3.5:9b"]))
