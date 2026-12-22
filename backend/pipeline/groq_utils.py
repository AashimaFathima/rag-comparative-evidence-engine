
import logging
import os
import random
import re
import time

from dotenv import load_dotenv
from groq import Groq, RateLimitError

load_dotenv()

logger = logging.getLogger(__name__)

MODEL_NAME = "openai/gpt-oss-20b"

client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
    max_retries=0,
    timeout=120.0
)

MAX_RATE_LIMIT_RETRIES = 5


def _seconds_from_header(value):

    if not value:
        return None

    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass

    match = re.fullmatch(
        r"\s*([0-9.]+)\s*(ms|s|m)?\s*",
        str(value),
        re.I
    )

    if not match:
        return None

    amount = float(match.group(1))
    unit = (match.group(2) or "s").lower()

    if unit == "ms":
        return amount / 1000.0

    if unit == "m":
        return amount * 60.0

    return amount


def _retry_delay(error, attempt):

    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}

    delay = _seconds_from_header(
        headers.get("retry-after")
    )

    if delay is None:
        delay = _seconds_from_header(
            headers.get("x-ratelimit-reset-tokens")
        )

    if delay is None:

        match = re.search(
            r"try again in\s+([0-9.]+)s",
            str(error),
            re.I
        )

        if match:
            delay = float(match.group(1))

    if delay is None:
        delay = min(2 ** (attempt + 1), 30)

    return delay + random.uniform(0.1, 0.4)


def create_chat_completion(
    stage: str = "unspecified",
    **kwargs
):
    """
    Shared Groq request function.

    Logs:
    - Pipeline stage
    - Prompt tokens
    - Completion tokens
    - Total tokens
    - Rate-limit retries
    - Other API errors
    """

    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):

        try:

            response = client.chat.completions.create(
                **kwargs
            )

            usage = getattr(response, "usage", None)

            if usage:

                prompt_tokens = getattr(
                    usage, "prompt_tokens", 0
                )

                completion_tokens = getattr(
                    usage, "completion_tokens", 0
                )

                total_tokens = getattr(
                    usage, "total_tokens", 0
                )

                logger.info(
                    "[GROQ USAGE] stage=%s | "
                    "prompt=%s | completion=%s | total=%s",
                    stage,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens
                )

            else:

                logger.info(
                    "[GROQ SUCCESS] stage=%s | token usage unavailable",
                    stage
                )

            return response

        except RateLimitError as error:

            if attempt >= MAX_RATE_LIMIT_RETRIES:

                logger.exception(
                    "[GROQ 429 EXHAUSTED] stage=%s",
                    stage
                )

                raise

            delay = _retry_delay(error, attempt)

            logger.warning(
                "[GROQ 429 RETRY] stage=%s | "
                "attempt=%d/%d | wait=%.2fs",
                stage,
                attempt + 1,
                MAX_RATE_LIMIT_RETRIES,
                delay
            )

            time.sleep(delay)

        except Exception as error:

            logger.exception(
                "[GROQ API ERROR] stage=%s | type=%s",
                stage,
                type(error).__name__
            )

            raise

    raise RuntimeError("Groq retry loop exited unexpectedly")
