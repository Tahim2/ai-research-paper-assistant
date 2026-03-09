import pickle
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np

from src.utils import ensure_dir


class FaissVectorStore:
    def __init__(self, persist_dir: str = "vectorstore") -> None:
        self.persist_dir = ensure_dir(persist_dir)
        self.index = None
        self.documents: List[Dict[str, Any]] = []

    def build(self, documents: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        if len(documents) == 0:
            raise ValueError("No documents provided to build the vector store.")

        if embeddings.size == 0:
            raise ValueError("Embeddings are empty.")

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        self.index = index
        self.documents = documents

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.index is None:
            raise ValueError("Vector store is not built or loaded.")

        query_embedding = np.asarray(query_embedding, dtype="float32")
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            item = {
                "content": self.documents[idx]["content"],
                "metadata": self.documents[idx]["metadata"],
                "similarity_score": float(score),
            }
            results.append(item)

        return results

    def save(self) -> None:
        if self.index is None:
            raise ValueError("Nothing to save. Build or load the index first.")

        faiss.write_index(self.index, str(Path(self.persist_dir) / "index.faiss"))

        with open(Path(self.persist_dir) / "documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)

    def load(self) -> None:
        index_path = Path(self.persist_dir) / "index.faiss"
        docs_path = Path(self.persist_dir) / "documents.pkl"

        if not index_path.exists() or not docs_path.exists():
            raise FileNotFoundError("Saved FAISS files not found in vectorstore/")

        self.index = faiss.read_index(str(index_path))

        with open(docs_path, "rb") as f:
            self.documents = pickle.load(f)