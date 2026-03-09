import re
from pathlib import Path
from typing import List, Dict, Any


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_filename(filename: str) -> str:
    filename = filename.strip().replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9._-]", "_", filename)


def short_preview(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def get_paper_names(documents: List[Dict[str, Any]]) -> List[str]:
    names = {
        doc.get("metadata", {}).get("source", "unknown.pdf")
        for doc in documents
    }
    return sorted(names)


def get_documents_for_paper(documents: List[Dict[str, Any]], paper_name: str) -> List[Dict[str, Any]]:
    return [
        doc for doc in documents
        if doc.get("metadata", {}).get("source") == paper_name
    ]


def build_context(documents: List[Dict[str, Any]], max_chars: int = 12000) -> str:
    parts = []
    total = 0

    for doc in documents:
        source = doc.get("metadata", {}).get("source", "unknown.pdf")
        page = doc.get("metadata", {}).get("page", "?")
        content = doc.get("content", "").strip()

        chunk_text = f"[Source: {source}, page {page}]\n{content}\n"
        if total + len(chunk_text) > max_chars:
            break

        parts.append(chunk_text)
        total += len(chunk_text)

    return "\n".join(parts).strip()