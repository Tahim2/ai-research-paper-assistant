from typing import List, Dict, Any

from src.llm_client import GroqLLM
from src.utils import build_context


AUDIENCE_GUIDE = {
    "General": "Give a balanced explanation that is clear and practical.",
    "Student": "Explain simply and highlight learning value.",
    "Researcher": "Focus on novelty, method quality, evidence strength, and research gaps.",
    "Clinician": "Focus on applicability, safety, evidence quality, and workflow fit.",
    "Business/Product": "Focus on value, deployment feasibility, adoption risk, and operational fit.",
}


class PaperAnalyzer:
    def __init__(self, llm: GroqLLM) -> None:
        self.llm = llm

    def analyze(
        self,
        paper_name: str,
        paper_docs: List[Dict[str, Any]],
        audience: str = "General",
    ) -> str:
        context = build_context(paper_docs, max_chars=12000)
        audience_hint = AUDIENCE_GUIDE.get(audience, AUDIENCE_GUIDE["General"])

        system_prompt = (
            "You are a practical research paper analyst. "
            "Your job is to judge usefulness, evidence quality, and real-world fit using only the provided text."
        )

        user_prompt = f"""
Paper name: {paper_name}
Audience: {audience}
Audience guidance: {audience_hint}

Context:
{context}

Return markdown with these sections:
## Problem Being Solved
- What practical problem does this paper target?

## Key Contributions
- 3 to 5 bullets.

## Methodology Snapshot
- Brief explanation of the method.

## Evidence Strength
- How convincing are the results from the provided text?

## Deployment / Adoption Considerations
- What would matter in real-world use?
- Mention data needs, complexity, workflow fit, interpretability, or operational issues if supported.

## Risks and Limitations
- 3 to 5 bullets.
- If something is not clearly stated, say so.

## Best-Fit Use Cases
- 3 bullets.

## Recommendation
- One short paragraph:
  Should someone evaluate, pilot, adopt, or treat this cautiously?

Rules:
- Do not invent facts.
- If evidence is incomplete, say that directly.
- Prefer practical usefulness over academic wording.
""".strip()

        return self.llm.generate(system_prompt, user_prompt, max_tokens=1000)