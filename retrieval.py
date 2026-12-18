"""Measure retrieval quality on the RBI document. No LLM is used, so it takes seconds.

Run: uv run python evals/retrieval.py
"""

import json
from pathlib import Path

from nbfc_rag.config import KYC
from nbfc_rag.index import Searcher, load_embeddings, open_chroma
from nbfc_rag.metrics import evidence_in, score

FOLDER = Path(__file__).parent
KS = (1, 3, 5, 10)
COLUMNS = ("hit", "recall", "precision", "best_precision", "context_precision", "mrr")
METHODS = {
    "meaning only": lambda hit: hit.vector_rank,
    "keyword only": lambda hit: hit.keyword_rank,
    "combined (used by the chatbot)": lambda hit: -hit.score,
}


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    return {name: round(sum(r[name] for r in rows) / len(rows), 3) for name in COLUMNS}


def main() -> None:
    questions = json.loads((FOLDER / "retrieval_questions.json").read_text(encoding="utf-8"))
    searcher = Searcher(open_chroma(load_embeddings(offline=True)), KYC.document_id)
    relevant_counts = []
    for item in questions:
        pieces = [evidence_in(d, item["evidence"]) for d in searcher.documents.values()]
        missing = set(range(len(item["evidence"]))) - set().union(*pieces)
        if missing:
            raise ValueError(f"Evidence {missing} of '{item['question']}' is in no chunk")
        relevant_counts.append(sum(map(bool, pieces)))

    results, weak = {}, []
    for method, rank in METHODS.items():
        ranked = []
        for item in questions:
            hits = [h for h in searcher.search(item["question"], k=40) if rank(h) is not None]
            ranked.append([evidence_in(h.document, item["evidence"])
                           for h in sorted(hits, key=rank)])
        groups = {
            "all": range(len(questions)),
            "single": [i for i, q in enumerate(questions) if len(q["evidence"]) == 1],
            "multi": [i for i, q in enumerate(questions) if len(q["evidence"]) > 1],
        }
        for group, members in groups.items():
            for k in KS:
                results[f"{method} | {group} | {k}"] = average(
                    [score(ranked[i], len(questions[i]["evidence"]), relevant_counts[i], k)
                     for i in members])
        if method.startswith("combined"):
            weak = [(score(found, len(q["evidence"]), n, 5)["recall"], q["question"])
                    for q, found, n in zip(questions, ranked, relevant_counts)]

    for group, label in (("all", f"ALL {len(questions)} QUESTIONS"),
                         ("single", "SINGLE-FACT QUESTIONS"), ("multi", "MULTI-PART QUESTIONS")):
        print(f"\n{label}\n{'':32}{'k':>3}" + "".join(f"{c:>19}" for c in COLUMNS))
        for method in METHODS if group == "all" else list(METHODS)[-1:]:
            for k in KS:
                row = results[f"{method} | {group} | {k}"]
                print(f"{method:32}{k:>3}" + "".join(f"{row[c]:>19.2f}" for c in COLUMNS))
    print("\nEvidence missing from the top 5 (combined):")
    for recall, question in sorted(weak):
        if recall < 1:
            print(f"  recall {recall:.2f}  {question}")

    (FOLDER / "results").mkdir(exist_ok=True)
    (FOLDER / "results/retrieval.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
