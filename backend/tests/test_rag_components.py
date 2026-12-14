import unittest

from backend.RAG.bm25_retriever import BM25Retriever
from backend.RAG.document_loader import load_and_chunk_documents
from backend.RAG.tokenizer import tokenize_for_bm25


class RAGComponentTests(unittest.TestCase):
    def test_chinese_tokenizer_keeps_terms_as_bigrams(self):
        tokens = tokenize_for_bm25("舌苔白腻")
        self.assertIn("舌苔", tokens)
        self.assertIn("白腻", tokens)

    def test_bm25_prefers_matching_document(self):
        documents = [
            {"title": "舌象", "content": "舌苔白腻和齿痕的客观描述"},
            {"title": "运动", "content": "八段锦和太极拳属于传统运动"},
        ]
        results = BM25Retriever(documents).search("舌苔齿痕", k=2)
        self.assertEqual(results[0][0], 0)

    def test_knowledge_manifest_produces_unique_chunks(self):
        chunks = load_and_chunk_documents()
        chunk_ids = [chunk["chunk_id"] for chunk in chunks]
        self.assertGreaterEqual(len(chunks), 10)
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))
        self.assertTrue(all(chunk["source_url"] for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
