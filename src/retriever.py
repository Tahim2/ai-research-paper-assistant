from typing import Optional, List, Dict, Any

from src.embeddings import EmbeddingModel
from src.vectorstore import FaissVectorStore


class Retriever:
    def __init__(self, vectorstore: FaissVectorStore, embedder: EmbeddingModel) -> None:
        self.vectorstore = vectorstore
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.20,
        filter_paper: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_embedding = self.embedder.encode_query(query)

        search_k = max(top_k * 3, top_k)
        raw_results = self.vectorstore.search(query_embedding, top_k=search_k)

        filtered_results = []
        for item in raw_results:
            source = item.get("metadata", {}).get("source")
            score = item.get("similarity_score", 0.0)

            if filter_paper and source != filter_paper:
                continue

            if score >= score_threshold:
                filtered_results.append(item)

            if len(filtered_results) >= top_k:
                break

        if not filtered_results:
            fallback = []
            for item in raw_results:
                source = item.get("metadata", {}).get("source")
                if filter_paper and source != filter_paper:
                    continue
                fallback.append(item)
                if len(fallback) >= top_k:
                    break
            return fallback

        return filtered_results[:top_k]