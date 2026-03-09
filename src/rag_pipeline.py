from typing import Dict, Any, Optional

from src.llm_client import GroqLLM
from src.retriever import Retriever
from src.utils import build_context, short_preview


AUDIENCE_GUIDE = {
    "General": "Give a balanced explanation that is clear and practical.",
    "Student": "Explain simply, define technical terms, and emphasize understanding.",
    "Researcher": "Focus on methods, assumptions, evidence quality, and technical nuance.",
    "Clinician": "Focus on applicability, safety, evidence strength, and limitations in practice.",
    "Business/Product": "Focus on business value, deployment feasibility, risks, and adoption potential.",
}

ANSWER_MODE_GUIDE = {
    "Concise Answer": "Be brief and direct.",
    "Practical Answer": "Emphasize actionable implications, deployment value, and best next steps.",
    "Critical Review": "Emphasize limitations, evidence gaps, assumptions, and where caution is needed.",
}


class ResearchPaperAssistant:
    def __init__(self, retriever: Retriever, llm: GroqLLM) -> None:
        self.retriever = retriever
        self.llm = llm

    def ask(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.20,
        filter_paper: Optional[str] = None,
        audience: str = "General",
        answer_mode: str = "Practical Answer",
    ) -> Dict[str, Any]:
        results = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
            filter_paper=filter_paper,
        )

        if not results:
            return {
                "answer": "No relevant context was found in the indexed papers.",
                "sources": [],
                "confidence": 0.0,
            }

        confidence = round(
            sum(item["similarity_score"] for item in results) / len(results), 3
        )

        sources = [
            {
                "source": item["metadata"].get("source", "unknown.pdf"),
                "page": item["metadata"].get("page", "?"),
                "score": item["similarity_score"],
                "preview": short_preview(item["content"], 400),
            }
            for item in results
        ]

        if not self.llm.is_available():
            fallback_answer = "GROQ_API_KEY not found. Here are the most relevant excerpts:\n\n"
            fallback_answer += "\n\n".join(
                [
                    f"- {src['source']} (page {src['page']}): {src['preview']}"
                    for src in sources
                ]
            )
            return {
                "answer": fallback_answer,
                "sources": sources,
                "confidence": confidence,
            }

        context = build_context(results, max_chars=12000)
        audience_hint = AUDIENCE_GUIDE.get(audience, AUDIENCE_GUIDE["General"])
        answer_mode_hint = ANSWER_MODE_GUIDE.get(answer_mode, ANSWER_MODE_GUIDE["Practical Answer"])

        system_prompt = (
            "You are a grounded research paper assistant. "
            "Use only the provided paper excerpts. "
            "Do not invent findings. "
            "If evidence is weak, partial, or absent, say that clearly."
        )

        user_prompt = f"""
Audience: {audience}
Audience guidance: {audience_hint}

Answer mode: {answer_mode}
Mode guidance: {answer_mode_hint}

Question:
{query}

Context:
{context}

Return markdown with these sections:
## Direct Answer
- Answer the question clearly.

## Evidence from the Papers
- 2 to 5 bullet points.
- Mention source file and page when possible.

## Real-World Implications
- Explain how the answer matters in practice.

## Risks / Gaps
- Mention uncertainties, limitations, or missing evidence.

## Suggested Next Step
- Suggest what the user should do next based on the evidence.

Rules:
- Stay faithful to the provided context only.
- If the answer is not fully supported, say so.
- Avoid generic filler.
""".strip()

        answer = self.llm.generate(system_prompt, user_prompt, max_tokens=1000)

        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
        }