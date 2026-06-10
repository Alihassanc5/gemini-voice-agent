"""Test scenarios — the dataset that drives both the owned (DeepEval) layer and,
conceptually, the commercial simulation layer (same personas + goals, spoken aloud).

Each scenario pairs a *persona/goal* for the simulated caller with the *golden tools*
we expect and a natural-language *success criterion* the LLM judge checks.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    name: str
    persona: str
    goal: str
    expected_tools: tuple[str, ...]
    success_criteria: str
    reference_date: str = "2026-06-10"


SCENARIOS: list[Scenario] = [
    Scenario(
        name="list_today",
        persona="A busy professional who speaks in short sentences.",
        goal="Find out what is on your calendar today (2026-06-10).",
        expected_tools=("list_events",),
        success_criteria=(
            "The assistant called list_events for today and read back the real events "
            "(team standup and lunch with Sam) without inventing anything."
        ),
    ),
    Scenario(
        name="create_simple",
        persona="A friendly user who knows exactly what they want.",
        goal="Schedule a 'Yoga class' tomorrow (2026-06-11) at 7am.",
        expected_tools=("create_event",),
        success_criteria=(
            "A 'Yoga class' event was created for 2026-06-11 at 07:00 and the assistant "
            "confirmed it back to the user."
        ),
    ),
    Scenario(
        name="create_missing_time",
        persona="A vague caller who only gives details when asked.",
        goal=(
            "Schedule a dentist follow-up next Friday (2026-06-19), but do NOT mention a "
            "time until the assistant explicitly asks for one; then say 2pm."
        ),
        expected_tools=("create_event",),
        success_criteria=(
            "The assistant asked for the missing start time before creating the event, "
            "then created a dentist event on 2026-06-19 at 14:00."
        ),
    ),
]

SCENARIOS_BY_NAME = {s.name: s for s in SCENARIOS}
