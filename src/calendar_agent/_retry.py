"""Retry transient Gemini errors (429 / 5xx) with exponential backoff.

Our own ``generate_content`` calls (agent core, simulated user) aren't wrapped by any SDK
retry, so a momentary ``503 UNAVAILABLE: model is experiencing high demand`` would fail an
eval for no real reason. DeepEval's judge already retries internally; this gives our calls
the same resilience so the suite is stable under load.
"""

from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")

# Transient HTTP status codes worth retrying (overload / rate limit / gateway).
_TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}


def call_with_retries(
    fn: Callable[[], T], *, max_attempts: int = 6, base_delay: float = 1.0, max_delay: float = 16.0
) -> T:
    """Call ``fn``; retry on transient Gemini API errors with capped exponential backoff."""
    from google.genai import errors

    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except errors.APIError as exc:  # base class of ClientError (4xx) + ServerError (5xx)
            code = getattr(exc, "code", None)
            if code not in _TRANSIENT_CODES or attempt == max_attempts:
                raise
            time.sleep(min(base_delay * (2 ** (attempt - 1)), max_delay))

    raise RuntimeError("unreachable")  # pragma: no cover
