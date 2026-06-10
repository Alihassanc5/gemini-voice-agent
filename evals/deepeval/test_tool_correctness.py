"""Deterministic tool-call evals — run fully offline, no API key needed.

Tool Correctness  -> did the agent call the right tool(s)?
Argument Correctness -> did it call them with the right arguments?

Both are non-LLM metrics, so they run in CI against the frozen recordings in
``recorded_runs.py``. These are the anchor tests: green with zero secrets.
"""

import pytest
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall

from evals.deepeval.offline_model import NoOpModel
from evals.deepeval.recorded_runs import RECORDINGS

# Tool/argument correctness are deterministic set comparisons. We hand the metric a no-op
# judge so it constructs without demanding any provider API key — it never calls an LLM here.
_OFFLINE_JUDGE = NoOpModel()


@pytest.mark.parametrize("run", RECORDINGS, ids=[r.scenario for r in RECORDINGS])
def test_tool_correctness_names(run):
    """The agent called exactly the tools we expected (by name)."""
    test_case = LLMTestCase(
        input=f"[{run.scenario}]",
        actual_output=run.final_reply,
        tools_called=[ToolCall(name=t.name) for t in run.tools_called],
        expected_tools=[ToolCall(name=t.name) for t in run.expected_tools],
    )
    metric = ToolCorrectnessMetric(model=_OFFLINE_JUDGE)
    metric.measure(test_case)
    assert metric.is_successful(), f"{run.scenario}: tool mismatch (score={metric.score})"


@pytest.mark.parametrize("run", RECORDINGS, ids=[r.scenario for r in RECORDINGS])
def test_argument_correctness(run):
    """The agent called the tools with the right arguments (e.g. correct date/time)."""
    # ToolCallParams lives in deepeval.test_case; skip cleanly if the enum moved.
    ToolCallParams = pytest.importorskip("deepeval.test_case").ToolCallParams

    test_case = LLMTestCase(
        input=f"[{run.scenario}]",
        actual_output=run.final_reply,
        tools_called=[
            ToolCall(name=t.name, input_parameters=t.args) for t in run.tools_called
        ],
        expected_tools=[
            ToolCall(name=t.name, input_parameters=t.args) for t in run.expected_tools
        ],
    )
    metric = ToolCorrectnessMetric(
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS], model=_OFFLINE_JUDGE
    )
    metric.measure(test_case)
    assert metric.is_successful(), (
        f"{run.scenario}: argument mismatch (score={metric.score})"
    )
