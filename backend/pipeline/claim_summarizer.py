
import json
import logging
from typing import List, Dict

from langchain_core.prompts import PromptTemplate

from pipeline.groq_utils import (
    MODEL_NAME,
    create_chat_completion
)

logger = logging.getLogger(__name__)

PROMPT_PATH = "prompts/summarize_claim.txt"
BATCH_SIZE = 3


SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summaries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "summary": {"type": "string"}
                },
                "required": ["id", "summary"],
                "additionalProperties": False
            }
        }
    },
    "required": ["summaries"],
    "additionalProperties": False
}


def load_prompt() -> str:

    with open(PROMPT_PATH, encoding="utf-8") as file:
        return file.read()


def _summarize_batch(
    claims: List[Dict],
    prompt_template: str
) -> List[Dict]:

    eligible = []
    results = list(claims)

    for index, claim in enumerate(claims):

        evidence = claim.get("evidence", "")

        if isinstance(evidence, str) and evidence.strip():

            eligible.append({
                "id": index,
                "evidence": evidence.strip()
            })

    if not eligible:
        return results

    summary_prompt = PromptTemplate.from_template(
        template=prompt_template,
        template_format="mustache"
    )

    formatted_prompt = summary_prompt.format(
        CLAIMS=json.dumps(eligible, ensure_ascii=False)
    )

    try:

        completion = create_chat_completion(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarise each evidence item independently "
                        "in one neutral sentence. Do not add facts or "
                        "mix information between items. "
                        "Return only the required JSON."
                    )
                },
                {
                    "role": "user",
                    "content": formatted_prompt
                }
            ],
            temperature=0,
            max_tokens=500,
            reasoning_effort="low",
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "claim_summaries",
                    "strict": True,
                    "schema": SUMMARY_SCHEMA
                }
            }
        )

        choice = completion.choices[0]
        raw = choice.message.content or ""

        if choice.finish_reason == "length":
            raise ValueError(
                "Summarisation response was truncated"
            )

        parsed = json.loads(raw)

        summary_items = parsed.get("summaries")

        if not isinstance(summary_items, list):
            raise ValueError("Invalid summaries list")

        summary_map = {
            item["id"]: item["summary"].strip()
            for item in summary_items
            if (
                isinstance(item, dict)
                and type(item.get("id")) is int
                and isinstance(item.get("summary"), str)
                and item["summary"].strip()
            )
        }

        for item in eligible:

            claim_id = item["id"]
            summary = summary_map.get(claim_id)

            if summary:

                results[claim_id] = {
                    **claims[claim_id],
                    "claim": summary
                }

        logger.info(
            "Summarised %d/%d claims in one batch",
            len(summary_map),
            len(eligible)
        )

        return results

    except Exception:

        logger.exception(
            "Batch summarisation failed. "
            "Preserving original claims."
        )

        return results


def summarize_claims(claims: List[Dict]) -> List[Dict]:

    if not claims:
        return []

    try:
        prompt_template = load_prompt()

    except Exception:

        logger.exception(
            "Could not load summarisation prompt"
        )

        return claims

    summarized = []

    for start in range(0, len(claims), BATCH_SIZE):

        batch = claims[start:start + BATCH_SIZE]

        summarized_batch = _summarize_batch(
            batch,
            prompt_template
        )

        summarized.extend(summarized_batch)

    return summarized
