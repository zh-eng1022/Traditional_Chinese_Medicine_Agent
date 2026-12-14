import json
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_ROOT = PROJECT_ROOT / "backend" / "data" / "knowledge"
MANIFEST_PATH = KNOWLEDGE_ROOT / "manifest.json"


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = [part.strip() for part in re.split(r"(?<=[。！？；])", text) if part.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > max_chars:
            chunks.append(current)
            current = current[-overlap:] + sentence
        else:
            current += sentence
    if current:
        chunks.append(current)
    return chunks


def _parse_markdown(path: Path) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    heading = path.stem
    buffer: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            if buffer:
                sections.append((heading, "\n".join(buffer).strip()))
            heading = line[3:].strip()
            buffer = []
        elif line.startswith("# "):
            continue
        elif line:
            buffer.append(line)
    if buffer:
        sections.append((heading, "\n".join(buffer).strip()))
    return [(title, content) for title, content in sections if content]


def load_and_chunk_documents(
    manifest_path: Path = MANIFEST_PATH,
    max_chars: int = 450,
    overlap: int = 60,
) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunks: list[dict[str, Any]] = []
    for document in manifest:
        source_path = manifest_path.parent / document["file"]
        sections = _parse_markdown(source_path)
        chunk_number = 0
        for chapter, section_text in sections:
            for content in _split_long_text(section_text, max_chars, overlap):
                chunks.append(
                    {
                        "chunk_id": f"{document['id']}_{chunk_number:03d}",
                        "document_id": document["id"],
                        "title": document["title"],
                        "chapter": chapter,
                        "content": content,
                        "source": document["source"],
                        "source_url": document["source_url"],
                        "scope": document.get("scope", "健康教育"),
                        "applicable_population": document.get("applicable_population", ["一般人群"]),
                        "tags": document.get("tags", []),
                        "usage_note": document.get("usage_note", "自主整理摘要"),
                    }
                )
                chunk_number += 1
    return chunks
