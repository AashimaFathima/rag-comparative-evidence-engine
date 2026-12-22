
import json
import logging

from langchain_core.prompts import PromptTemplate

from pipeline.groq_utils import (
    MODEL_NAME,
    create_chat_completion
)

logger = logging.getLogger(__name__)


def _safe_json_load(raw: str):

    if not isinstance(raw, str):
        return None

    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None

    except (json.JSONDecodeError, TypeError):

        start = raw.find("{")
        end = raw.rfind("}")

        if start == -1 or end < start:
            return None

        try:
            parsed = json.loads(raw[start:end + 1])
            return parsed if isinstance(parsed, dict) else None

        except (json.JSONDecodeError, TypeError):
            return None


def rank_claims(
    question: str,
    claims: list,
    prompt_template: str,
    paper_id: str = "unknown"
) -> list:

    """
    Rank all claims together by relevance.

    On LLM failure or invalid ranking,
    preserve original ordering.
    """

    if not claims or len(claims) <= 1:
        return claims

    claims_block = "\n".join(
        f"{index + 1}. {claim.get('claim', '')}"
        for index, claim in enumerate(claims)
    )

    ranking_prompt = PromptTemplate.from_template(
        template=prompt_template,
        template_format="mustache"
    )

    formatted_prompt = ranking_prompt.format(
        QUESTION=question,
        CLAIMS=claims_block
    )

    prompt = formatted_prompt + f"""

RANKING INSTRUCTIONS:

Rank all {len(claims)} claims by relevance to the research question.

Return every original claim index exactly once.
Use 1-based indexing.
Do not create, remove or modify claims.

Return ONLY valid JSON in this format:

{{
    "ranking": [2, 1, 3]
}}
"""

    try:

        completion = create_chat_completion(
            stage=f"claim_ranking:{paper_id}",
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rank every supplied claim by relevance "
                        "to the research question. Preserve all "
                        "original claim indices exactly once."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0,
            max_tokens=200,
            reasoning_effort="low",
            response_format={
                "type": "json_object"
            }
        )

        choice = completion.choices[0]
        raw = choice.message.content or ""

        if choice.finish_reason == "length":
            raise ValueError("Ranking response was truncated")

        parsed = _safe_json_load(raw)

        if parsed is None:
            raise ValueError("Malformed ranking JSON")

        order = parsed.get("ranking")

        expected = list(range(1, len(claims) + 1))

        if (
            not isinstance(order, list)
            or any(type(index) is not int for index in order)
            or sorted(order) != expected
        ):

            raise ValueError(
                "Ranking must contain every original index exactly once"
            )

        ranked_claims = [
            claims[index - 1]
            for index in order
        ]

        logger.info(
            "Ranking successful for %s: %d claims",
            paper_id,
            len(ranked_claims)
        )

        return ranked_claims

    except Exception:

        logger.exception(
            "Ranking failed for %s. Preserving original order.",
            paper_id
        )

        return claims
