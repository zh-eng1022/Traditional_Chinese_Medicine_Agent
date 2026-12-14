import json
import logging
import pickle
from pathlib import Path
from threading import Lock
from typing import Any

import faiss
from sentence_transformers import SentenceTransformer

from backend.RAG.bm25_retriever import BM25Retriever
from backend.RAG.document_loader import MANIFEST_PATH, load_and_chunk_documents
from backend.config import settings


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = PROJECT_ROOT / "faiss_index" / "TCM_index.faiss"
DOCS_JSON_PATH = PROJECT_ROOT / "faiss_index" / "TCM_docs.json"
LEGACY_DOCS_PATH = PROJECT_ROOT / "faiss_index" / "TCM_docs.pkl"


class TCMRetriever:
    """Hybrid dense/BM25 retriever with RRF and optional reranking."""

    def __init__(self) -> None:
        if not INDEX_PATH.exists():
            raise RuntimeError("RAG 索引不存在，请先运行 python -m backend.RAG.index_builder")

        self.documents = self._load_documents()
        self.index = faiss.read_index(str(INDEX_PATH))
        self.dense_available = self.index.ntotal == len(self.documents)
        self.embedding_model = None
        if self.dense_available:
            self.embedding_model = SentenceTransformer(
                settings.RAG_MODEL_NAME,
                device=settings.RAG_DEVICE,
            )
        else:
            logger.warning(
                "FAISS 索引有 %s 条向量，但知识库有 %s 个知识块；"
                "重建索引前暂时使用 BM25 检索",
                self.index.ntotal,
                len(self.documents),
            )

        for index, document in enumerate(self.documents):
            document.setdefault("chunk_id", f"legacy_{index:03d}")
            document.setdefault("document_id", document["chunk_id"])
            document.setdefault("source", document.get("title", "本地知识库"))
            document.setdefault("source_url", "")
            document.setdefault("chapter", document.get("title", ""))

        self.bm25 = BM25Retriever(self.documents)
        self._reranker = None
        self._reranker_unavailable = False
        self._reranker_lock = Lock()

    @staticmethod
    def _load_documents() -> list[dict[str, Any]]:
        if DOCS_JSON_PATH.exists():
            return json.loads(DOCS_JSON_PATH.read_text(encoding="utf-8"))
        if MANIFEST_PATH.exists():
            return load_and_chunk_documents()
        if LEGACY_DOCS_PATH.exists():
            with LEGACY_DOCS_PATH.open("rb") as file:
                return pickle.load(file)
        raise RuntimeError("RAG 文档不存在，请先构建知识索引")

    def _dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self.dense_available or self.embedding_model is None:
            return []
        query_vector = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        distances, indices = self.index.search(query_vector, min(k, len(self.documents)))
        return [
            (int(index), float(distance))
            for distance, index in zip(distances[0], indices[0])
            if index >= 0 and distance <= settings.RAG_MAX_DISTANCE
        ]

    def _get_reranker(self):
        if not settings.RAG_ENABLE_RERANKER or self._reranker_unavailable:
            return None
        if self._reranker is not None:
            return self._reranker
        with self._reranker_lock:
            if self._reranker is not None:
                return self._reranker
            try:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(
                    settings.RAG_RERANKER_MODEL,
                    device=settings.RAG_RERANKER_DEVICE,
                )
            except Exception:
                self._reranker_unavailable = True
                logger.exception("RAG 重排序模型加载失败，自动退回 RRF 排序")
        return self._reranker

    def _rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        reranker = self._get_reranker()
        if reranker is None or not candidates:
            return candidates
        pairs = [[query, candidate["content"]] for candidate in candidates]
        scores = reranker.predict(pairs)
        for candidate, score in zip(candidates, scores):
            candidate["reranker_score"] = float(score)
        return sorted(candidates, key=lambda item: item["reranker_score"], reverse=True)

    def retrieve(self, query: str, k: int | None = None) -> list[dict[str, Any]]:
        if not query.strip() or not self.documents:
            return []

        retrieval_k = min(settings.RAG_RETRIEVAL_K, len(self.documents))
        dense_results = self._dense_search(query, retrieval_k)
        sparse_results = self.bm25.search(query, retrieval_k)

        fused_scores: dict[int, float] = {}
        metadata: dict[int, dict[str, float]] = {}
        for rank, (index, distance) in enumerate(dense_results, start=1):
            fused_scores[index] = fused_scores.get(index, 0.0) + 1 / (settings.RAG_RRF_K + rank)
            metadata.setdefault(index, {})["dense_distance"] = distance
        for rank, (index, bm25_score) in enumerate(sparse_results, start=1):
            fused_scores[index] = fused_scores.get(index, 0.0) + 1 / (settings.RAG_RRF_K + rank)
            metadata.setdefault(index, {})["bm25_score"] = bm25_score

        ranked_indices = sorted(fused_scores, key=fused_scores.get, reverse=True)
        candidates: list[dict[str, Any]] = []
        for index in ranked_indices:
            candidate = dict(self.documents[index])
            candidate["rrf_score"] = fused_scores[index]
            candidate.update(metadata.get(index, {}))
            candidates.append(candidate)

        candidates = self._rerank(query, candidates)
        final_k = min(k or settings.RAG_FINAL_K, len(candidates))
        return candidates[:final_k]


retriever = TCMRetriever()


def retrieve(user_input: str, k: int | None = None) -> list[dict[str, Any]]:
    return retriever.retrieve(user_input, k)
