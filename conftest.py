"""Pytest setup shared by the eval suite."""

import os

import pytest
from dotenv import load_dotenv

load_dotenv()
load_dotenv(".env.local", override=True)  # deepeval login writes CONFIDENT_API_KEY here


def _has_api_key() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))


@pytest.fixture
def reference_date() -> str:
    """Fixed 'today' so relative-date reasoning lines up with the seeded demo events."""
    return "2026-06-10"


@pytest.fixture(scope="session")
def run_scenario():
    """Run a scenario's simulated conversation once and memoize it.

    Several metrics evaluate the same scenario (tool use, task completion, groundedness);
    caching means we talk to Gemini once per scenario instead of once per metric — fewer
    calls, smaller burst, far fewer transient 503s.
    """
    cache: dict[str, object] = {}

    def _run(scenario):
        if scenario.name not in cache:
            from calendar_agent import CalendarAgent
            from evals.deepeval.simulated_user import SimulatedUser, run_conversation

            agent = CalendarAgent(reference_date=scenario.reference_date)
            sim = SimulatedUser(scenario.persona, scenario.goal)
            cache[scenario.name] = run_conversation(agent, sim, scenario=scenario.name)
        return cache[scenario.name]

    return _run


def pytest_collection_modifyitems(config, items):
    """Auto-skip `live` tests when there's no API key, so `pytest` is green offline."""
    if _has_api_key():
        return
    skip_live = pytest.mark.skip(reason="no GOOGLE_API_KEY set — skipping live Gemini tests")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
