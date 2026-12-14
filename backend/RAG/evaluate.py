import argparse
import json
import time
from pathlib import Path

from backend.RAG.retriever import retrieve


DEFAULT_DATASET = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "knowledge"
    / "evaluation"
    / "retrieval_eval.jsonl"
)


def load_dataset(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate(path: Path, k: int) -> dict[str, float]:
    dataset = load_dataset(path)
    hits = 0
    recall = 0.0
    reciprocal_rank = 0.0
    elapsed = 0.0
    for example in dataset:
        started = time.perf_counter()
        results = retrieve(example["question"], k=k)
        elapsed += time.perf_counter() - started
        relevant = set(example["relevant_document_ids"])
        result_ids = [result["document_id"] for result in results]
        recall += len(set(result_ids) & relevant) / len(relevant) if relevant else 0.0
        matched_rank = next(
            (rank for rank, document_id in enumerate(result_ids, start=1) if document_id in relevant),
            None,
        )
        if matched_rank is not None:
            hits += 1
            reciprocal_rank += 1 / matched_rank

    count = len(dataset)
    return {
        f"recall@{k}": recall / count if count else 0.0,
        f"hit_rate@{k}": hits / count if count else 0.0,
        "mrr": reciprocal_rank / count if count else 0.0,
        "average_latency_ms": elapsed * 1000 / count if count else 0.0,
        "examples": float(count),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TCM hybrid retrieval")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("-k", type=int, default=3)
    arguments = parser.parse_args()
    print(json.dumps(evaluate(arguments.dataset, arguments.k), ensure_ascii=False, indent=2))
