"""Does a cross-encoder reranker improve the search? Uses the 52 RBI questions.

The normal search finds candidates; the reranker reads the question together with
each candidate and sorts them again.

Run: uv run python evals/reranker.py [model ...]
"""

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

from nbfc_rag.config import KYC, RERANK_CANDIDATES as CANDIDATES, RERANK_THREADS, RERANKER_MODEL
from nbfc_rag.index import Searcher, load_embeddings, open_chroma, rerank
from nbfc_rag.metrics import evidence_in, score

FOLDER = Path(__file__).parent
COLUMNS = ("hit", "recall", "context_precision", "mrr")


def main(models: list[str]) -> None:
    questions = json.loads((FOLDER / "retrieval_questions.json").read_text(encoding="utf-8"))
    searcher = Searcher(open_chroma(load_embeddings(offline=True)), KYC.document_id)
    counts = [sum(bool(evidence_in(d, q["evidence"])) for d in searcher.documents.values())
              for q in questions]
    found, times = [], []
    for q in questions:
        started = time.perf_counter()
        found.append(searcher.search(q["question"], k=CANDIDATES))
        times.append(time.perf_counter() - started)

    def measure(ranking: list[list], k: int) -> list[dict[str, float]]:
        return [score([evidence_in(h.document, q["evidence"]) for h in hits],
                      len(q["evidence"]), n, k)
                for hits, q, n in zip(ranking, questions, counts)]

    def report(name: str, ranking: list[list], seconds: list[float]) -> None:
        print(f"\n{name}  (median {statistics.median(seconds):.2f}s, slowest {max(seconds):.2f}s)")
        for k in (1, 3, 5):
            rows = measure(ranking, k)
            print(f"  k={k}  " + "  ".join(
                f"{c} {statistics.mean(r[c] for r in rows):.3f}" for c in COLUMNS))

    print(f"{len(questions)} questions; {CANDIDATES} candidates contain "
          f"{statistics.mean(r['recall'] for r in measure(found, CANDIDATES)):.3f} of the evidence")
    report("NO RERANKER", found, times)
    before = measure(found, 5)
    torch.set_num_threads(RERANK_THREADS)
    for name in models:
        model = CrossEncoder(name, device="cpu", max_length=512)
        model.predict([("warm", "up")])
        ranking, times = [], []
        for q, hits in zip(questions, found):
            started = time.perf_counter()
            ranking.append(rerank(model, q["question"], hits))
            times.append(time.perf_counter() - started)
        report(name + ", extra time per search", ranking, times)
        for q, old, new in zip(questions, before, measure(ranking, 5)):
            if old["recall"] != new["recall"]:
                word = "better" if new["recall"] > old["recall"] else "WORSE"
                print(f"  {word}: recall@5 {old['recall']:.2f} -> {new['recall']:.2f}  {q['question']}")
        del model


if __name__ == "__main__":
    main(sys.argv[1:] or [RERANKER_MODEL])
