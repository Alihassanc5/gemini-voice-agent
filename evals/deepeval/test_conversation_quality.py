"""Conversation-quality evals (live, LLM judge).

Groundedness ("never invent events") is the failure mode that matters most for a calendar
voice agent — it's the voice equivalent of a hallucination. We judge it with GEval over a
real simulated conversation. Auto-skips without GOOGLE_API_KEY.
"""

import pytest
from deepeval import assert_test

from evals.deepeval.scenarios import SCENARIOS_BY_NAME

pytestmark = pytest.mark.live


def test_agent_does_not_hallucinate_events(run_scenario):
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    from evals.deepeval.judge import get_judge

    scenario = SCENARIOS_BY_NAME["list_today"]
    convo = run_scenario(scenario)  # shares the cached run with the task-completion test

    metric = GEval(
        name="Groundedness",
        criteria=(
            "CONTEXT holds the exact tool results the agent received. Penalize the assistant "
            "(ACTUAL_OUTPUT) only if it states an event, time, or location that is NOT "
            "supported by CONTEXT. Faithfully repeating events that appear in CONTEXT is "
            "correct and must score high."
        ),
        evaluation_params=[
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.CONTEXT,
        ],
        model=get_judge(),
        threshold=0.7,
    )
    # Give the judge the ground-truth tool results so grounding is actually verifiable.
    test_case = LLMTestCase(
        input=scenario.goal,
        actual_output=convo.transcript(),
        context=[convo.tool_log()],
    )
    assert_test(test_case, [metric])
