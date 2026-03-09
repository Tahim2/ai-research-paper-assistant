from typing import List, Dict, Any

from src.llm_client import GroqLLM
from src.utils import build_context


AUDIENCE_GUIDE = {
    "General": "Give a balanced explanation that is clear and practical.",
    "Student": "Explain simply, define technical ideas, and focus on learning value.",
    "Researcher": "Focus on research novelty, methods, evidence, and technical nuance.",
    "Clinician": "Focus on applicability, safety, clinical utility, and evidence quality.",
    "Business/Product": "Focus on business value, deployment feasibility, and adoption risk.",
}


class PaperSummarizer:
    def __init__(self, llm: GroqLLM) -> None:
        self.llm = llm

    def summarize(
        self,
        paper_name: str,
        paper_docs: List[Dict[str, Any]],
        audience: str = "General",
        summary_type: str = "Executive Summary",
    ) -> str:
        context = build_context(paper_docs, max_chars=12000)
        audience_hint = AUDIENCE_GUIDE.get(audience, AUDIENCE_GUIDE["General"])

        system_prompt = (
            "You are a research summarization assistant. "
            "Create useful summaries for real-world decision-making. "
            "Use only the provided text and do not invent details."
        )

        user_prompt = f"""
Paper name: {paper_name}
Audience: {audience}
Audience guidance: {audience_hint}
Summary type: {summary_type}

Context:
{context}

Return markdown with these sections:
## Bottom Line
- 2 to 3 sentences with the main takeaway.

## Problem the Paper Tries to Solve
- What real problem is being addressed?

## What the Paper Actually Does
- Explain the core method or approach.

## Strongest Evidence / Results
- What results support the claims?

## Real-World Relevance
- Why this matters outside the paper.

## Important Caveats
- Limitations, assumptions, or missing evidence.

## Recommended Next Step
- Based on the paper, what should a reader do next?

Rules:
- Keep it grounded in the text.
- If something is not clearly stated, say that.
- Make it useful, not just descriptive.
""".strip()

        return self.llm.generate(system_prompt, user_prompt, max_tokens=1000)

    def compare_papers(
        self,
        paper_a_name: str,
        paper_a_docs: List[Dict[str, Any]],
        paper_b_name: str,
        paper_b_docs: List[Dict[str, Any]],
        audience: str = "General",
    ) -> str:
        context_a = build_context(paper_a_docs, max_chars=7000)
        context_b = build_context(paper_b_docs, max_chars=7000)
        audience_hint = AUDIENCE_GUIDE.get(audience, AUDIENCE_GUIDE["General"])

        system_prompt = (
            "You are a research comparison assistant. "
            "Compare papers for practical decision-making using only the provided excerpts."
        )

        user_prompt = f"""
Audience: {audience}
Audience guidance: {audience_hint}

Paper A: {paper_a_name}
Context A:
{context_a}

Paper B: {paper_b_name}
Context B:
{context_b}

Return markdown with these sections:
## Shared Problem
## What Paper A Contributes
## What Paper B Contributes
## Evidence Strength Comparison
## Practical Trade-Offs
## Risks / Limitations
## Which One to Prefer and When

Rules:
- Base the comparison only on the text provided.
- If one paper lacks enough evidence in the excerpt, say that clearly.
- Focus on decision value, not generic comparison.
""".strip()

        return self.llm.generate(system_prompt, user_prompt, max_tokens=1100)