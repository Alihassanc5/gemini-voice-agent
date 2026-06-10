"""A no-op judge model for DeepEval's *deterministic* metrics.

DeepEval 4.x eagerly initializes a judge model when you construct a metric — even
``ToolCorrectnessMetric``, whose scoring is pure set comparison and never actually calls an
LLM (unless you pass ``available_tools``). Left to its default it builds an OpenAI client and
demands ``OPENAI_API_KEY``.

Passing any ``DeepEvalBaseLLM`` instance short-circuits that. This one raises if it's ever
actually invoked, so it can't silently mask a metric that secretly needs a real judge.
"""

from __future__ import annotations

from deepeval.models import DeepEvalBaseLLM


class NoOpModel(DeepEvalBaseLLM):
    def load_model(self):
        return None

    def generate(self, *args, **kwargs) -> str:
        raise RuntimeError(
            "NoOpModel was invoked — this metric needs a real judge; use evals/deepeval/judge.py"
        )

    async def a_generate(self, *args, **kwargs) -> str:
        raise RuntimeError(
            "NoOpModel was invoked — this metric needs a real judge; use evals/deepeval/judge.py"
        )

    def get_model_name(self) -> str:
        return "noop"
