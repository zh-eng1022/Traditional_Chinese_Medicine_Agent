import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from backend.RAG.document_loader import load_and_chunk_documents
from backend.config import settings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = PROJECT_ROOT / "faiss_index"
INDEX_PATH = INDEX_DIR / "TCM_index.faiss"
DOCS_PATH = INDEX_DIR / "TCM_docs.json"


def build_and_save_index() -> None:
    documents = load_and_chunk_documents()
    if not documents:
        raise RuntimeError("知识库为空，无法构建索引")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] 加载嵌入模型: {settings.RAG_MODEL_NAME}")
    model = SentenceTransformer(settings.RAG_MODEL_NAME, device=settings.RAG_DEVICE)
    texts = [
        f"标题：{doc['title']}\n章节：{doc['chapter']}\n标签：{'、'.join(doc['tags'])}\n正文：{doc['content']}"
        for doc in documents
    ]
    print(f"[2/4] 生成 {len(texts)} 个知识块的向量")
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print(f"[3/4] 构建 IndexFlatL2，向量维度={embeddings.shape[1]}")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))

    DOCS_PATH.write_text(
        json.dumps(documents, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[4/4] 索引已保存: {INDEX_PATH}")
    print(f"      文档已保存: {DOCS_PATH}")


if __name__ == "__main__":
    build_and_save_index()
