"""End-to-end evals: a simulated caller actually talks to the agent, then an LLM judge
scores task completion and groundedness.

These are `live` (real Gemini calls) and auto-skip without GOOGLE_API_KEY. The simulated
conversation + LLM-judge pattern here is exactly what the commercial layer automates over
audio — this is the owned, in-repo version you can run for free in CI on every PR.
"""

import pytest
from deepeval import assert_test

from evals.deepeval.scenarios import SCENARIOS

pytestmark = pytest.mark.live


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.name for s in SCENARIOS])
def test_expected_tools_were_called(scenario, run_scenario):
    """Each scenario's golden tool shows up at least once in the real run."""
    convo = run_scenario(scenario)
    called = set(convo.tool_names())
    for tool in scenario.expected_tools:
        assert tool in called, (
            f"{scenario.name}: expected tool '{tool}' was never called.\n"
            f"Transcript:\n{convo.transcript()}"
        )


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.name for s in SCENARIOS])
def test_task_completion(scenario, run_scenario):
    """An LLM judge confirms the caller's goal was actually accomplished."""
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    from evals.deepeval.judge import get_judge

    convo = run_scenario(scenario)
    test_case = LLMTestCase(
        input=scenario.goal,
        actual_output=convo.transcript(),
        expected_output=scenario.success_criteria,
    )
    metric = GEval(
        name="Task Completion",
        criteria=(
            "Given the caller's goal (input) and the success criteria (expected output), "
            "decide whether the assistant's conversation (actual output) actually achieved "
            "the goal. Reward correct tool outcomes and accurate confirmations."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        model=get_judge(),
        threshold=0.7,
    )
    assert_test(test_case, [metric])
