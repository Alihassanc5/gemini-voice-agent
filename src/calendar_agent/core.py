"""The agent 'brain' in text mode — deterministic and eval-friendly.

``CalendarAgent.send()`` runs one user turn through Gemini with the calendar tools and
returns both the spoken reply and the *structured tool calls* the model made. Exposing
the tool calls is what lets DeepEval check Tool Correctness / Argument Correctness without
scraping transcripts.

The voice bot (voice_bot.py) uses the same system prompt and the same tool dispatcher, so
findings here transfer to the deployed voice agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as date_cls
from typing import Any

from . import config
from ._retry import call_with_retries
from .calendar_store import CalendarStore
from .tools import execute_tool, google_tool


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass
class TurnResult:
    reply: str
    tool_calls: list[ToolCall] = field(default_factory=list)


def _extract_text(content) -> str:
    parts = getattr(content, "parts", None) or []
    return "".join(p.text for p in parts if getattr(p, "text", None))


class CalendarAgent:
    """Text-mode calendar agent backed by Gemini function calling."""

    def __init__(
        self,
        store: CalendarStore | None = None,
        *,
        client=None,
        model: str | None = None,
        reference_date: str | None = None,
        api_key: str | None = None,
    ):
        self.store = store or CalendarStore()
        self.model = model or config.DEFAULT_TEXT_MODEL
        # Fixed reference date keeps relative-date reasoning ("tomorrow") reproducible.
        self.reference_date = reference_date or date_cls.today().isoformat()
        self._client = client  # lazily created so importing this module needs no key
        self._api_key = api_key
        self._contents: list = []

    @property
    def client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                api_key=self._api_key or config.get_api_key(),
                http_options={"timeout": 30_000},  # ms; prevents silent SSL hangs
            )
        return self._client

    def _system_instruction(self) -> str:
        return f"{config.SYSTEM_INSTRUCTION}\nThe current date is {self.reference_date}."

    def send(self, user_text: str, *, max_tool_iterations: int = 5) -> TurnResult:
        """Run one user turn; return the reply plus every tool call made along the way."""
        from google.genai import types

        self._contents.append(
            types.Content(role="user", parts=[types.Part(text=user_text)])
        )
        cfg = types.GenerateContentConfig(
            system_instruction=self._system_instruction(),
            tools=[google_tool()],
        )

        tool_calls: list[ToolCall] = []
        for _ in range(max_tool_iterations):
            response = call_with_retries(
                lambda: self.client.models.generate_content(
                    model=self.model, contents=self._contents, config=cfg
                )
            )
            candidate = response.candidates[0]
            self._contents.append(candidate.content)

            function_calls = [
                p.function_call
                for p in (candidate.content.parts or [])
                if getattr(p, "function_call", None)
            ]
            if not function_calls:
                return TurnResult(reply=_extract_text(candidate.content), tool_calls=tool_calls)

            response_parts = []
            for fc in function_calls:
                args = dict(fc.args or {})
                result = execute_tool(self.store, fc.name, args)
                tool_calls.append(ToolCall(name=fc.name, args=args, result=result))
                response_parts.append(
                    types.Part.from_function_response(name=fc.name, response=result)
                )
            # Function results are fed back with role "user" per the google-genai pattern.
            self._contents.append(types.Content(role="user", parts=response_parts))

        return TurnResult(
            reply="Sorry, I got stuck handling that request.", tool_calls=tool_calls
        )
