from typing import List, Dict, Any


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end]

        if end < text_length:
            last_break = max(
                chunk.rfind("\n\n"),
                chunk.rfind(". "),
                chunk.rfind(" "),
            )
            if last_break > int(chunk_size * 0.6):
                end = start + last_break + 1
                chunk = text[start:end]

        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(0, end - chunk_overlap)

    return chunks


def chunk_documents(
    page_docs: List[Dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Dict[str, Any]]:
    chunked_docs = []

    for doc in page_docs:
        content = doc["content"]
        metadata = doc["metadata"].copy()

        text_chunks = split_text(
            content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for idx, chunk in enumerate(text_chunks, start=1):
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_id"] = f"{metadata['paper_id']}_p{metadata['page']}_c{idx}"

            chunked_docs.append(
                {
                    "content": chunk,
                    "metadata": chunk_metadata,
                }
            )

    return chunked_docs