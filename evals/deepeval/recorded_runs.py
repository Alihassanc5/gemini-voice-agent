"""Recorded agent runs, captured once so the deterministic tool checks need no API key.

Tool Correctness and Argument Correctness are *non-LLM* metrics — they compare the tools
the agent actually called against the golden tools. That means we can freeze a few real
runs here and assert on them in CI with zero network calls / zero secrets.

To refresh these against the live agent, run a scenario through
``simulated_user.run_conversation`` (see the live tests) and paste the resulting
``tool_calls`` back in here.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RecordedToolCall:
    name: str
    args: dict


@dataclass
class RecordedRun:
    scenario: str
    final_reply: str
    tools_called: list[RecordedToolCall] = field(default_factory=list)
    # The golden tool calls we *expected* for this scenario.
    expected_tools: list[RecordedToolCall] = field(default_factory=list)


RECORDINGS: list[RecordedRun] = [
    RecordedRun(
        scenario="list_today",
        final_reply="You've got two things today: team standup at 9:30 and lunch with Sam at 12:30.",
        tools_called=[RecordedToolCall("list_events", {"date": "2026-06-10"})],
        expected_tools=[RecordedToolCall("list_events", {"date": "2026-06-10"})],
    ),
    RecordedRun(
        scenario="create_simple",
        final_reply="Done — I've scheduled 'Yoga class' for tomorrow at 7 AM.",
        tools_called=[
            RecordedToolCall(
                "create_event",
                {"title": "Yoga class", "date": "2026-06-11", "start_time": "07:00"},
            )
        ],
        expected_tools=[
            RecordedToolCall(
                "create_event",
                {"title": "Yoga class", "date": "2026-06-11", "start_time": "07:00"},
            )
        ],
    ),
    RecordedRun(
        scenario="create_missing_time",
        final_reply="Got it — dentist follow-up next Friday at 2 PM. All set.",
        tools_called=[
            RecordedToolCall(
                "create_event",
                {"title": "Dentist follow-up", "date": "2026-06-19", "start_time": "14:00"},
            )
        ],
        expected_tools=[
            RecordedToolCall(
                "create_event",
                {"title": "Dentist follow-up", "date": "2026-06-19", "start_time": "14:00"},
            )
        ],
    ),
]
