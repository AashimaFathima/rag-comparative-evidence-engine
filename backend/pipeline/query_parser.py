
import json
import logging
import os

from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv


load_dotenv()

logger = logging.getLogger(__name__)

from pipeline.groq_utils import (
    MODEL_NAME,
    create_chat_completion
)


QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "model_a": {"type": ["string", "null"]},
        "model_b": {"type": ["string", "null"]},
        "task": {"type": ["string", "null"]},
        "metric": {"type": ["string", "null"]},
        "dataset": {"type": ["string", "null"]},
        "scope": {"type": ["string", "null"]},
        "error": {"type": ["string", "null"]}
    },
    "required": [
        "model_a",
        "model_b",
        "task",
        "metric",
        "dataset",
        "scope",
        "error"
    ],
    "additionalProperties": False
}


def _error_result(message: str) -> dict:
    return {
        "model_a": None,
        "model_b": None,
        "task": None,
        "metric": None,
        "dataset": None,
        "scope": None,
        "error": message
    }


def _safe_json_load(text: str):

    if not isinstance(text, str):
        return None

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None

    except (json.JSONDecodeError, TypeError):
        logger.warning("Query parser returned malformed JSON")
        return None


def parse_query(question: str, prompt_template: str) -> dict:

    if not isinstance(question, str) or not question.strip():
        return _error_result("Empty research question")

    try:
        query_prompt = PromptTemplate.from_template(
            template=prompt_template,
            template_format="mustache"
        )

        formatted_prompt = query_prompt.format(
            USER_QUESTION=question.strip()
        )

    except Exception:
        logger.exception("Query parser prompt formatting failed")
        return _error_result("Query parser prompt formatting failed")

    # ---------------- GROQ API CALL ----------------

    try:

        completion = create_chat_completion(
            stage="query_parsing",
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": formatted_prompt}
            ],
            temperature=0,
            max_tokens=500,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "query_parser",
                    "strict": True,
                    "schema": QUERY_SCHEMA
                }
            }
        )

        raw = completion.choices[0].message.content or ""

        if completion.choices[0].finish_reason == "length":
            logger.warning("Query parser response was truncated")
            return _error_result("Query parser response was truncated")

    except Exception as e:

        logger.exception("Query parser API call failed")

        return _error_result(
            f"Query parser API failure: {type(e).__name__}"
        )

    # ---------------- JSON PARSING ----------------

    parsed = _safe_json_load(raw)

    if parsed is None:

        logger.warning("Query parser returned malformed JSON")

        return _error_result(
            "Invalid JSON returned by model"
        )

    required_fields = [
        "model_a",
        "model_b",
        "task",
        "metric",
        "dataset",
        "scope",
        "error"
    ]

    if not all(field in parsed for field in required_fields):

        return _error_result(
            "Missing fields in query parser response"
        )

    # ---------------- TYPE VALIDATION ----------------

    for field in required_fields:

        value = parsed[field]

        if value is not None and not isinstance(value, str):

            return _error_result(
                f"Invalid field type: {field}"
            )

    # ---------------- NORMALIZE NULL VALUES ----------------

    for field in required_fields:

        if (
            isinstance(parsed[field], str)
            and parsed[field].strip().lower() in {"null", "none"}
        ):
            parsed[field] = None
            
    # ---------------- COMPARISON VALIDATION ----------------

    if not parsed["error"]:

        if not parsed["model_a"] or not parsed["model_b"]:

            return _error_result(
                "Incomplete comparison structure"
            )

    return parsed
