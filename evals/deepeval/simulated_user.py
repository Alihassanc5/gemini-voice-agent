"""An LLM-driven simulated caller.

This is the heart of the owned eval layer: instead of hand-writing every user turn,
a Gemini model role-plays a persona with a goal and talks to the agent until the goal is
met (or it gives up). The result is a full transcript plus every tool call the agent made,
ready to hand to DeepEval's metrics.

The commercial layer (Coval/Cekura) does the same thing but over real audio with accents,
noise, and barge-in — see evals/sim_platform/README.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from calendar_agent import config
from calendar_agent._retry import call_with_retries
from calendar_agent.core import CalendarAgent, ToolCall

_END = "<END>"

_SIM_SYSTEM = """\
You are role-playing a person talking to a calendar voice assistant. Stay in character.

Persona: {persona}
Your goal for this call: {goal}

Rules:
- Speak naturally, ONE short turn at a time, like a real person on a call.
- Only reveal details when it's natural or when the assistant asks.
- Do not narrate or describe actions; just say your line.
- When your goal is fully accomplished (or clearly impossible), reply with exactly {end}
  and nothing else.
"""


@dataclass
class Turn:
    role: str  # "user" (the caller) or "assistant" (the agent)
    content: str


@dataclass
class ConversationResult:
    scenario: str
    turns: list[Turn] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)

    def transcript(self) -> str:
        speaker = {"user": "Caller", "assistant": "Assistant"}
        return "\n".join(f"{speaker[t.role]}: {t.content}" for t in self.turns)

    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]

    def tool_log(self) -> str:
        """Render the tool calls + their results — the ground truth a groundedness judge
        must check the agent's spoken claims against."""
        import json

        if not self.tool_calls:
            return "(no tools were called)"
        return "\n".join(
            f"{c.name}({json.dumps(c.args)}) -> {json.dumps(c.result)}" for c in self.tool_calls
        )


class SimulatedUser:
    """Generates the caller's next utterance given the conversation so far."""

    def __init__(self, persona: str, goal: str, *, client=None, model: str | None = None):
        self.persona = persona
        self.goal = goal
        self.model = model or config.DEFAULT_TEXT_MODEL
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                api_key=config.get_api_key(),
                http_options={"timeout": 30_000},  # ms; prevents silent SSL hangs
            )
        return self._client

    def _system(self) -> str:
        return _SIM_SYSTEM.format(persona=self.persona, goal=self.goal, end=_END)

    def next_message(self, turns: list[Turn]) -> str | None:
        """Return the caller's next line, or None when the caller is done (<END>)."""
        from google.genai import types

        # Present the agent's lines as the "other party" the caller is responding to.
        history = "\n".join(
            f"{'You' if t.role == 'user' else 'Assistant'}: {t.content}" for t in turns
        )
        prompt = (
            (f"Conversation so far:\n{history}\n\n" if history else "")
            + "Say your next line as the caller (or <END> if you're done):"
        )
        response = call_with_retries(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=self._system()),
            )
        )
        text = (response.text or "").strip()
        if not text or _END in text:
            return None
        return text


def run_conversation(
    agent: CalendarAgent, sim: SimulatedUser, *, scenario: str = "", max_turns: int = 6
) -> ConversationResult:
    """Drive a full simulated call and capture the transcript + tool calls."""
    result = ConversationResult(scenario=scenario)

    user_msg = sim.next_message(result.turns)  # opening line
    for _ in range(max_turns):
        if not user_msg:
            break
        result.turns.append(Turn("user", user_msg))

        agent_turn = agent.send(user_msg)
        result.turns.append(Turn("assistant", agent_turn.reply))
        result.tool_calls.extend(agent_turn.tool_calls)

        user_msg = sim.next_message(result.turns)

    return result
