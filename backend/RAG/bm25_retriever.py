import math
from collections import Counter
from typing import Callable

from backend.RAG.tokenizer import tokenize_for_bm25


class BM25Retriever:
    def __init__(
        self,
        documents: list[dict],
        tokenizer: Callable[[str], list[str]] = tokenize_for_bm25,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = documents
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.tokenized_documents = [
            tokenizer(f"{doc.get('title', '')} {doc.get('chapter', '')} {doc.get('content', '')}")
            for doc in documents
        ]
        self.document_lengths = [len(tokens) for tokens in self.tokenized_documents]
        self.average_length = (
            sum(self.document_lengths) / len(self.document_lengths)
            if self.document_lengths
            else 0.0
        )
        self.term_frequencies = [Counter(tokens) for tokens in self.tokenized_documents]
        document_frequency: Counter[str] = Counter()
        for tokens in self.tokenized_documents:
            document_frequency.update(set(tokens))
        self.document_frequency = document_frequency

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self.documents or not query.strip():
            return []

        query_tokens = set(self.tokenizer(query))
        total_documents = len(self.documents)
        scored: list[tuple[int, float]] = []
        for index, frequencies in enumerate(self.term_frequencies):
            score = 0.0
            length = self.document_lengths[index]
            for token in query_tokens:
                frequency = frequencies.get(token, 0)
                if frequency == 0:
                    continue
                containing_documents = self.document_frequency[token]
                inverse_document_frequency = math.log(
                    1 + (total_documents - containing_documents + 0.5) / (containing_documents + 0.5)
                )
                denominator = frequency + self.k1 * (
                    1 - self.b
                    + self.b * length / max(self.average_length, 1.0)
                )
                score += inverse_document_frequency * frequency * (self.k1 + 1) / denominator
            if score > 0:
                scored.append((index, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: min(k, len(scored))]
