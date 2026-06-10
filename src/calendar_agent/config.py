"""Shared configuration: one system prompt + model IDs used everywhere.

Keeping the prompt in a single place is what makes the evals meaningful — the text
agent we test in CI uses the exact instructions the voice agent runs in production.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# The voice agent should sound natural and never invent calendar data. The same
# instructions are handed to the Gemini Live native-audio model in voice_bot.py.
SYSTEM_INSTRUCTION = """\
You are "Cal", a warm, concise voice assistant that manages the user's calendar.
You can look things up and schedule new events by calling tools.

Rules:
- Keep spoken replies short and natural — usually one sentence.
- When the user asks what's on their schedule, call `list_events`. Never invent events;
  only describe what the tool returns.
- To create an event you MUST have a title, a date, and a start time. If any of those
  are missing, ask ONE short follow-up question instead of guessing or making them up.
- Before creating an event, briefly confirm the title, date, and start time out loud.
- Resolve relative dates ("today", "tomorrow", "next Friday") against the current date
  provided below, and pass concrete ISO dates (YYYY-MM-DD) and 24h times (HH:MM) to tools.
- After a tool runs, tell the user the outcome in plain language.
"""

# Latest Gemini Flash for the text brain + simulated user + judge.
DEFAULT_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash")

# Native-audio (speech-to-speech) model for the Pipecat voice pipeline.
DEFAULT_VOICE_MODEL = os.getenv(
    "GEMINI_VOICE_MODEL", "models/gemini-2.5-flash-native-audio-preview-12-2025"
)

# Judge model for DeepEval's LLM-as-judge metrics.
DEFAULT_JUDGE_MODEL = os.getenv("DEEPEVAL_JUDGE_MODEL", "gemini-3.5-flash")


def get_api_key() -> str | None:
    """Return the Gemini API key from either common env var name."""
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
