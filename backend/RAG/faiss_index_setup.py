"""Backward-compatible entry point for rebuilding the knowledge index."""

from backend.RAG.index_builder import build_and_save_index


if __name__ == "__main__":
    build_and_save_index()
