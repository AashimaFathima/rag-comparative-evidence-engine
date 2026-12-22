import json
import logging
import re
import time

from langchain_core.prompts import PromptTemplate

from pipeline.groq_utils import (
    MODEL_NAME,
    create_chat_completion
)

logger = logging.getLogger(__name__)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "evidence": {"type": "string"}
                },
                "required": ["claim", "evidence"],
                "additionalProperties": False
            }
        }
    },
    "required": ["claims"],
    "additionalProperties": False
}


def safe_json_load(text: str):

    if not isinstance(text, str):
        return None

    try:
        parsed = json.loads(text)

        return parsed if isinstance(parsed, dict) else None

    except (json.JSONDecodeError, TypeError):
        return None


def _heuristic_extract_from_text(
    text: str,
    max_claims: int = 5
):
    """
    Conservative fallback used only when
    structured LLM extraction fails.
    """

    keywords = [
        "significant",
        "no significant",
        "increased",
        "decreased",
        "improved",
        "worse",
        "better",
        "compared to",
        "compared with",
        "equivalent",
        "similar",
        "performance",
        "outcome",
        "score",
        "p <",
        "p =",
        "effect size",
        "confidence interval",
        "factuality",
        "accuracy",
        "hallucination",
        "human preference",
        "reward model",
        "retrieval",
        "grounding",
        "bias",
        "toxicity",
        "cost",
        "emissions",
        "environmental",
        "diversity",
        "specificity",
        "faithfulness"
    ]

    candidates = []
    seen = set()

    for sentence in _SENT_SPLIT_RE.split(text):

        sentence = re.sub(
            r"\s+",
            " ",
            sentence
        ).strip()

        lower = sentence.lower()

        if (
            len(sentence) <= 30
            or not any(word in lower for word in keywords)
        ):
            continue

        key = lower[:250]

        if key in seen:
            continue

        seen.add(key)

        candidates.append({
            "claim": sentence[:600],
            "evidence": sentence[:1200]
        })

        if len(candidates) >= max_claims:
            break

    return candidates


def _build_fallback_claims(text: str):

    fallback_claims = _heuristic_extract_from_text(text)

    return [
        {
            "claim": item["claim"],
            "evidence": item["evidence"],
            "source": "explicit_fallback"
        }
        for item in fallback_claims
    ]


def extract_claims_per_paper(
    retrieved_chunks: dict,
    structured_query: dict,
    prompt_template: str,
    question: str
) -> dict:
    """
    Extract evidence-backed claims for each paper.

    Uses strict JSON Schema output.
    Falls back to heuristic extraction if the API fails.
    """

    results = {}

    def safe_str(value):
        return value.strip() if isinstance(value, str) else ""

    model_a = safe_str(structured_query.get("model_a"))
    model_b = safe_str(structured_query.get("model_b"))
    task = safe_str(structured_query.get("task"))

    for paper_id, chunks in retrieved_chunks.items():

        start_time = time.time()

        if not chunks:
            results[paper_id] = {"claims": []}

            logger.info(
                "Extraction skipped for %s: no retrieved chunks",
                paper_id
            )

            continue

        # ---------------- CONTEXT SELECTION ----------------

        chosen = chunks[:6]

        text_parts = [
            chunk.get("text", "").strip()
            for chunk in chosen
            if (
                isinstance(chunk, dict)
                and isinstance(chunk.get("text"), str)
                and chunk.get("text", "").strip()
            )
        ]

        combined_text = "\n\n".join(text_parts)

        if not combined_text:

            results[paper_id] = {"claims": []}

            logger.warning(
                "Extraction skipped for %s: retrieved chunks had no text",
                paper_id
            )

            continue

        # ---------------- PROMPT CONSTRUCTION ----------------

        try:
            extraction_prompt = PromptTemplate.from_template(
                template=prompt_template,
                template_format="mustache"
            )

            formatted_prompt = extraction_prompt.format(
                MODEL_A=model_a,
                MODEL_B=model_b,
                TASK=task,
                RETRIEVED_CHUNKS=combined_text
            )

        except Exception:
            logger.exception(
                "Claim extraction prompt formatting failed for paper %s",
                paper_id
            )

            results[paper_id] = {
                "claims": _build_fallback_claims(combined_text)
            }
            continue

        request_prompt = (
            f"Research question:\n{safe_str(question)}\n\n"
            "Extract claims only from the following paper evidence.\n\n"
            f"{formatted_prompt}"
        )

        # ---------------- LLM EXTRACTION ----------------

        try:

            completion = create_chat_completion(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract factual, evidence-supported findings "
                            "relevant to the research question. "
                            "Do not invent results or combine unsupported "
                            "findings. Return the requested JSON only."
                        )
                    },
                    {
                        "role": "user",
                        "content": request_prompt
                    }
                ],
                temperature=0,
                max_tokens=1600,
                reasoning_effort="low",
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "claim_extraction",
                        "strict": True,
                        "schema": EXTRACTION_SCHEMA
                    }
                }
            )

            choice = completion.choices[0]
            raw = choice.message.content or ""

            if choice.finish_reason == "length":
                raise ValueError(
                    "Extraction response was truncated"
                )

            parsed = safe_json_load(raw)

            if parsed is None:
                raise ValueError(
                    "Extraction response was not valid JSON"
                )

            model_claims = parsed.get("claims")

            if not isinstance(model_claims, list):
                raise ValueError(
                    "Extraction response did not contain a claims list"
                )

            extracted_claims = []

            for item in model_claims:

                claim_text = item.get("claim", "").strip()
                evidence_text = item.get("evidence", "").strip()

                if claim_text and evidence_text:

                    extracted_claims.append({
                        "claim": claim_text,
                        "evidence": evidence_text,
                        "source": "explicit"
                    })

            results[paper_id] = {
                "claims": extracted_claims
            }

            logger.info(
                "Extraction completed for %s: %d candidate claims "
                "from %d chunks in %.2fs",
                paper_id,
                len(extracted_claims),
                len(text_parts),
                time.time() - start_time
            )

        except Exception:

            logger.exception(
                "Structured claim extraction failed for %s. "
                "Using heuristic fallback.",
                paper_id
            )

            fallback = _build_fallback_claims(combined_text)

            results[paper_id] = {
                "claims": fallback
            }

            logger.warning(
                "Heuristic fallback produced %d claims for %s",
                len(fallback),
                paper_id
            )

    return results