"""A simple Gemini calendar voice agent and its testable text 'brain'.

The same system prompt and tool definitions back both:
  * ``core.CalendarAgent``  — a deterministic, text-mode agent used for evals.
  * ``voice_bot``           — a Pipecat + Gemini Live native-audio pipeline.
"""

from .calendar_store import CalendarStore, Event
from .core import CalendarAgent, ToolCall, TurnResult

__all__ = ["CalendarStore", "Event", "CalendarAgent", "ToolCall", "TurnResult"]
