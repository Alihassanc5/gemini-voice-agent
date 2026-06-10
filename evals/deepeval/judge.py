"""DeepEval LLM-as-judge model, wired to Gemini.

By default DeepEval judges with OpenAI; we point it at Gemini so the whole stack uses one
provider/key. The exact constructor has shifted across DeepEval releases, so we try the
known forms and raise a clear error if none match (only relevant for the live tests).
"""

from __future__ import annotations

from calendar_agent import config


def get_judge():
    from deepeval.models import GeminiModel

    model_name = config.DEFAULT_JUDGE_MODEL
    api_key = config.get_api_key()

    for kwargs in (
        {"model_name": model_name, "api_key": api_key},
        {"model": model_name, "api_key": api_key},
        {"model_name": model_name},
    ):
        try:
            return GeminiModel(**kwargs)
        except TypeError:
            continue
    raise RuntimeError(
        "Could not construct deepeval GeminiModel — check your deepeval version's API."
    )
