
import json
import logging

from langchain_core.prompts import PromptTemplate

from pipeline.groq_utils import (
    MODEL_NAME,
    create_chat_completion
)

logger = logging.getLogger(__name__)

ALLOWED_COVERAGE = {
    "direct_comparison",
    "single_sided"
}

VALIDATION_BATCH_SIZE = 4
MAX_EVIDENCE_CHARS = 1800


def safe_json_load(text: str):
    """Parse a JSON object from the model response."""

    if not isinstance(text, str):
        return None

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None

    except (json.JSONDecodeError, TypeError):
        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end < start:
            return None

        try:
            parsed = json.loads(text[start:end + 1])
            return parsed if isinstance(parsed, dict) else None

        except (json.JSONDecodeError, TypeError):
            return None


def validation_error(reason: str):
    """An API or parsing error must never approve a claim."""

    return {
        "status": "error",
        "is_valid": None,
        "coverage": None,
        "reason": reason
    }


def _validate_batch(
    question: str,
    structured_query: dict,
    claims: list,
    prompt_template: str,
    starting_index: int
) -> dict:
    """
    Validate several claims in one Groq request.

    Returns a dictionary mapping original claim indices
    to individual validation verdicts.
    """

    batch_items = []

    for offset, claim in enumerate(claims):

        claim_text = claim.get("claim", "")
        evidence_text = claim.get("evidence", "")

        if (
            not isinstance(claim_text, str)
            or not claim_text.strip()
            or not isinstance(evidence_text, str)
            or not evidence_text.strip()
        ):
            continue

        batch_items.append({
            "id": starting_index + offset,
            "claim": claim_text.strip(),
            "evidence": evidence_text.strip()[:MAX_EVIDENCE_CHARS]
        })

    results = {
        starting_index + offset: validation_error(
            "Claim was missing usable evidence or claim text"
        )
        for offset, claim in enumerate(claims)
    }

    if not batch_items:
        return results

    # ---------------- PROMPT CONSTRUCTION ----------------

    validation_prompt = PromptTemplate.from_template(
        template=prompt_template,
        template_format="mustache"
    )

    formatted_prompt = validation_prompt.format(
        QUESTION=question,
        STRUCTURED_QUERY=json.dumps(
            structured_query,
            ensure_ascii=False
        ),
        CLAIM="The claims are provided in the JSON batch below.",
        EVIDENCE="Each claim has its own corresponding evidence in the JSON batch."
    )

    batch_json = json.dumps(
        batch_items,
        ensure_ascii=False
    )

    prompt = formatted_prompt + f"""

ADDITIONAL BATCH VALIDATION INSTRUCTIONS:

Validate EVERY claim in the following JSON array independently.

Each item has:
- id: identifier that must be preserved
- claim: the candidate research claim
- evidence: its supporting paper text

Do not mix evidence between claims.
Do not assume that one claim is supported by another claim's evidence.
Do not invent findings.
A claim can be valid even if it discusses only one entity, provided
it is relevant to the research question and supported by its evidence.

Return exactly one verdict for every input ID.

The response MUST be a valid JSON object with this structure:

{{
    "results": [
        {{
            "id": 0,
            "is_valid": true,
            "coverage": "single_sided",
            "reason": "Brief explanation."
        }}
    ]
}}

Rules:
- is_valid must be a JSON boolean.
- coverage must be either "direct_comparison" or "single_sided".
- reason must be a non-empty string.
- Preserve every input ID exactly.
- Do not omit claims.
- Return JSON only.

CLAIMS TO VALIDATE:

{batch_json}
"""

    # ---------------- GROQ API CALL ----------------

    try:

        completion = create_chat_completion(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0,
            max_tokens=800,
            reasoning_effort="low",
            response_format={
                "type": "json_object"
            }
        )

        choice = completion.choices[0]
        raw = choice.message.content or ""

        if choice.finish_reason == "length":
            raise ValueError(
                "Batch validation response was truncated"
            )

    except Exception as error:

        logger.exception(
            "Batch validation API call failed"
        )

        reason = (
            f"Validator API failure: {type(error).__name__}"
        )

        return {
            item["id"]: validation_error(reason)
            for item in batch_items
        }

    # ---------------- JSON PARSING ----------------

    parsed = safe_json_load(raw)

    if parsed is None:

        logger.warning(
            "Batch validator returned malformed JSON"
        )

        return {
            item["id"]: validation_error(
                "Malformed validator response"
            )
            for item in batch_items
        }

    verdict_items = parsed.get("results")

    if not isinstance(verdict_items, list):

        logger.warning(
            "Batch validator response missing results array"
        )

        return {
            item["id"]: validation_error(
                "Missing validation results"
            )
            for item in batch_items
        }

    # ---------------- VERDICT VALIDATION ----------------

    expected_ids = {
        item["id"] for item in batch_items
    }

    received_ids = set()

    for item in verdict_items:

        if not isinstance(item, dict):
            continue

        claim_id = item.get("id")

        if (
            type(claim_id) is not int
            or claim_id not in expected_ids
            or claim_id in received_ids
        ):
            continue

        received_ids.add(claim_id)

        is_valid = item.get("is_valid")
        coverage = item.get("coverage")
        reason = item.get("reason")

        if type(is_valid) is not bool:
            results[claim_id] = validation_error(
                "Invalid is_valid field"
            )
            continue

        if (
            not isinstance(coverage, str)
            or coverage not in ALLOWED_COVERAGE
        ):
            results[claim_id] = validation_error(
                "Invalid coverage field"
            )
            continue

        if (
            not isinstance(reason, str)
            or not reason.strip()
        ):
            results[claim_id] = validation_error(
                "Missing validation reason"
            )
            continue

        results[claim_id] = {
            "status": "valid" if is_valid else "invalid",
            "is_valid": is_valid,
            "coverage": coverage,
            "reason": reason.strip()
        }

    # Any omitted ID remains an error; never approve by default.

    logger.info(
        "Batch validation: %d/%d verdicts received correctly",
        len(received_ids),
        len(batch_items)
    )

    return results


def validate_claims(
    question: str,
    structured_query: dict,
    claims: list,
    prompt_template: str
) -> list:
    """
    Validate claims in small batches.

    Output order always matches input claim order.
    """

    if not claims:
        return []

    final_results = [
        validation_error("Validation was not completed")
        for _ in claims
    ]

    for start in range(0, len(claims), VALIDATION_BATCH_SIZE):

        batch = claims[start:start + VALIDATION_BATCH_SIZE]

        batch_results = _validate_batch(
            question=question,
            structured_query=structured_query,
            claims=batch,
            prompt_template=prompt_template,
            starting_index=start
        )

        for offset in range(len(batch)):

            original_index = start + offset

            final_results[original_index] = batch_results.get(
                original_index,
                validation_error("Missing validator verdict")
            )

    valid_count = sum(
        1 for result in final_results
        if result.get("status") == "valid"
    )

    error_count = sum(
        1 for result in final_results
        if result.get("status") == "error"
    )

    logger.info(
        "Validation completed: %d claims, %d valid, %d errors",
        len(claims),
        valid_count,
        error_count
    )

    return final_results


def validate_claim(
    question: str,
    structured_query: dict,
    claim: dict,
    prompt_template: str
):
    """
    Backward-compatible single-claim interface.
    """

    results = validate_claims(
        question=question,
        structured_query=structured_query,
        claims=[claim],
        prompt_template=prompt_template
    )

    return results[0]
